"""Frame sources. The vision code only ever sees an iterator of Frame.

* FileSource plays a recorded clip, so everything downstream runs offline.
* OpenCvCamera opens a live camera through OpenCV (AVFoundation on macOS, V4L2 on Linux).
* FfmpegCamera opens a live camera through an ffmpeg subprocess, which gives
  explicit control over the capture mode on both platforms.
"""

from __future__ import annotations

import platform
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Protocol

import cv2
import numpy as np


@dataclass
class Frame:
    index: int
    t: float  # seconds. Live: time.monotonic() on arrival. File: clip time.
    image: np.ndarray  # BGR, uint8


class FrameSource(Protocol):
    def __iter__(self) -> Iterator[Frame]: ...
    def close(self) -> None: ...


class FileSource:
    """Plays a video file. Uses <clip>.timestamps.csv (one time per line) when present."""

    def __init__(self, path: str | Path, realtime: bool = False):
        self.path = Path(path)
        self.realtime = realtime
        self._cap = cv2.VideoCapture(str(self.path))
        if not self._cap.isOpened():
            raise IOError(f"cannot open {self.path}")
        ts = self.path.with_suffix(".timestamps.csv")
        self._timestamps = (
            [float(x) for x in ts.read_text().split()] if ts.exists() else None
        )

    @property
    def fps(self) -> float:
        return float(self._cap.get(cv2.CAP_PROP_FPS))

    @property
    def size(self) -> tuple[int, int]:
        return (
            int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )

    def __iter__(self) -> Iterator[Frame]:
        i = 0
        start = time.monotonic()
        while True:
            ok, img = self._cap.read()
            if not ok:
                return
            if self._timestamps and i < len(self._timestamps):
                t = self._timestamps[i]
            else:
                t = self._cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if self.realtime:
                delay = (start + t) - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
            yield Frame(i, t, img)
            i += 1

    def close(self) -> None:
        self._cap.release()


class OpenCvCamera:
    def __init__(self, index: int, width: int, height: int, fps: float, fourcc: str | None = "MJPG"):
        backend = cv2.CAP_AVFOUNDATION if platform.system() == "Darwin" else cv2.CAP_V4L2
        self.cap = cv2.VideoCapture(index, backend)
        if not self.cap.isOpened():
            raise IOError(f"cannot open camera {index}")
        if fourcc:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)

    def actual_mode(self) -> dict:
        c = self.cap
        return {
            "width": int(c.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(c.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps_reported": float(c.get(cv2.CAP_PROP_FPS)),
        }

    def __iter__(self) -> Iterator[Frame]:
        i = 0
        while True:
            ok, img = self.cap.read()
            t = time.monotonic()
            if not ok:
                return
            yield Frame(i, t, img)
            i += 1

    def close(self) -> None:
        self.cap.release()


def ffmpeg_input_args(device: str, width: int, height: int, fps: float, pixel_format: str | None = None) -> list[str]:
    """ffmpeg input arguments for a camera on this platform.

    macOS: device is the AVFoundation index or name ("0" or "USB Camera").
    Linux: device is a path such as /dev/video0; MJPEG is requested explicitly.
    """
    size = f"{width}x{height}"
    if platform.system() == "Darwin":
        args = ["-f", "avfoundation", "-framerate", f"{fps:g}", "-video_size", size]
        if pixel_format:
            args += ["-pixel_format", pixel_format]
        return args + ["-i", f"{device}:none"]
    return [
        "-f", "v4l2", "-input_format", pixel_format or "mjpeg",
        "-framerate", f"{fps:g}", "-video_size", size, "-i", device,
    ]


class FfmpegCamera:
    """Live frames decoded by ffmpeg and piped as raw BGR."""

    def __init__(self, device: str, width: int, height: int, fps: float, pixel_format: str | None = None):
        if not shutil.which("ffmpeg"):
            raise IOError("ffmpeg not found on PATH")
        self.width, self.height = width, height
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin"]
        cmd += ffmpeg_input_args(device, width, height, fps, pixel_format)
        cmd += ["-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)

    def __iter__(self) -> Iterator[Frame]:
        n = self.width * self.height * 3
        assert self.proc.stdout is not None
        i = 0
        while True:
            buf = _read_exact(self.proc.stdout, n)
            t = time.monotonic()
            if buf is None:
                return
            img = np.frombuffer(buf, np.uint8).reshape(self.height, self.width, 3)
            yield Frame(i, t, img)
            i += 1

    def stderr_text(self) -> str:
        if self.proc.poll() is None or self.proc.stderr is None:
            return ""
        return self.proc.stderr.read().decode(errors="replace")

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def _read_exact(stream, n: int) -> bytes | None:
    chunks, got = [], 0
    while got < n:
        b = stream.read(n - got)
        if not b:
            return None
        chunks.append(b)
        got += len(b)
    return b"".join(chunks)


class LatestFrame:
    """Reads a live source on a thread and keeps only the newest frame.

    For interactive tools whose loop is slower than the camera: without this,
    frames queue up and the picture lags further and further behind.
    """

    def __init__(self, source: FrameSource):
        self.source = source
        self._frame: Frame | None = None
        self._ended = False
        self._new = threading.Condition()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            for f in self.source:
                with self._new:
                    self._frame = f
                    self._new.notify_all()
                    if self._ended:
                        return
        finally:
            with self._new:
                self._ended = True
                self._new.notify_all()

    def get(self, after: int = -1, timeout: float = 5.0) -> Frame | None:
        """The newest frame with index > after, waiting for it. None when the source has ended or stalled."""
        with self._new:
            self._new.wait_for(lambda: self._ended or (self._frame and self._frame.index > after), timeout)
            f = self._frame
            return f if f and f.index > after else None

    def close(self) -> None:
        with self._new:
            self._ended = True
        self.source.close()
        self._thread.join(timeout=3)
