"""The bring-up script, exercised without a camera.

ffmpeg's lavfi test source stands in for the camera, so measure and record
run end to end. Skipped when ffmpeg is not installed.
"""

import importlib.util
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("camera_bringup", ROOT / "tools" / "camera_bringup.py")
cb = importlib.util.module_from_spec(spec)
sys.modules["camera_bringup"] = cb
spec.loader.exec_module(cb)

AVF_MODES = """
[avfoundation @ 0x1] Selected video size (1x1) is not supported by the device.
[avfoundation @ 0x1] Supported modes:
[avfoundation @ 0x1]   1920x1200@[5.000000 90.000000]fps
[avfoundation @ 0x1]   1280x720@[5.000000 120.000000]fps
[avfoundation @ 0x1] Selected pixel format (bogus) is not supported by the input device.
[avfoundation @ 0x1] Supported pixel formats:
[avfoundation @ 0x1]   uyvy422
[avfoundation @ 0x1]   yuyv422
[avfoundation @ 0x1]   nv12
"""

V4L2_FORMATS = """
ioctl: VIDIOC_ENUM_FMT
	Type: Video Capture

	[0]: 'MJPG' (Motion-JPEG, compressed)
		Size: Discrete 1920x1200
			Interval: Discrete 0.011s (90.000 fps)
			Interval: Discrete 0.017s (60.000 fps)
	[1]: 'YUYV' (YUYV 4:2:2)
		Size: Discrete 1920x1200
			Interval: Discrete 0.200s (5.000 fps)
"""


def test_parse_avfoundation():
    p = cb.parse_avfoundation_modes(AVF_MODES)
    assert p["modes"][0] == {"width": 1920, "height": 1200, "fps_min": 5.0, "fps_max": 90.0}
    assert p["pixel_formats"] == ["nv12", "uyvy422", "yuyv422"]
    devs = cb.parse_avfoundation_devices(
        "AVFoundation video devices:\n[x] [0] USB Camera\n[x] [1] FaceTime HD Camera\n"
        "AVFoundation audio devices:\n[x] [0] Mic\n")
    assert [d["name"] for d in devs] == ["USB Camera", "FaceTime HD Camera"]


def test_parse_v4l2():
    p = cb.parse_v4l2_formats(V4L2_FORMATS)
    assert {"format": "MJPG", "width": 1920, "height": 1200, "fps": 90.0} in p
    assert len(p) == 3


needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


@pytest.fixture
def fake_camera(monkeypatch):
    def lavfi(device, width, height, fps, pixel_format=None):
        return ["-re", "-f", "lavfi", "-i", f"testsrc2=size={width}x{height}:rate={fps:g}"]
    monkeypatch.setattr(cb, "ffmpeg_input_args", lavfi)
    import billiard_tracking.sources as sources
    monkeypatch.setattr(sources, "ffmpeg_input_args", lavfi)


def _args(tmp_path, **kw):
    base = dict(device="0", mode=[cb.Mode(320, 200, 30)], backend="ffmpeg", pixel_format=None,
                seconds=1.5, warmup=0.3, name="fake", notes="", codec="mjpeg", clips_dir=str(tmp_path / "clips"))
    base.update(kw)
    return SimpleNamespace(**base)


@needs_ffmpeg
def test_measure_reports_frame_rate(tmp_path, fake_camera):
    rep = cb.Report(tmp_path / "out")
    cb.cmd_measure(_args(tmp_path), rep)
    st = json.loads((tmp_path / "out" / "report.json").read_text())["measure"]["320x200@30"]
    assert st["frame_size"] == [320, 200]
    assert st["fps_measured"] == pytest.approx(30, rel=0.15)
    assert (tmp_path / "out" / "sample_320x200_30_first.png").exists()


@needs_ffmpeg
def test_record_writes_clip_and_timestamps(tmp_path, fake_camera, monkeypatch):
    monkeypatch.setattr(cb, "IS_MAC", False)
    rep = cb.Report(tmp_path / "out")
    cb.cmd_record(_args(tmp_path), rep)
    clips = list((tmp_path / "clips").glob("fake_*.mkv"))
    assert len(clips) == 1
    ts = clips[0].with_suffix(".timestamps.csv").read_text().split()
    assert len(ts) >= 30
    meta = json.loads(clips[0].with_suffix(".json").read_text())
    assert meta["fps_in_file"] == pytest.approx(30, rel=0.1)
