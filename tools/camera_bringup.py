#!/usr/bin/env python3
"""Camera bring-up: run this the day the camera arrives (see docs/hardware.md).

    uv run tools/camera_bringup.py list
    uv run tools/camera_bringup.py measure  --device 0 --mode 1920x1200@60 --seconds 10
    uv run tools/camera_bringup.py controls --device 0 --mode 1920x1200@60
    uv run tools/camera_bringup.py record   --device 0 --mode 1920x1200@60 --seconds 15 --name empty_table
    uv run tools/camera_bringup.py all      --device 0 --mode 1920x1200@60 --mode 1920x1200@90 --mode 1280x720@90

Every run writes into captures/bringup-<timestamp>/ (or --out): report.json with
every number, report.md for reading, sample PNG frames and clips. Pass the same
--out to several commands to collect one report.

--device is the AVFoundation index or name on macOS ("0", "USB Camera") and a
/dev/videoN path on Linux. --backend picks how frames are read:

  ffmpeg  (default) explicit mode selection on both platforms; needs ffmpeg on PATH
  opencv  cv2.VideoCapture; mode requests are often ignored on macOS, which this script reports

Camera controls are tried through every route available and each one is
checked two ways: what the driver reads back, and what the pixels do. A
control only counts as "held" when the pixels agree.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from billiard_tracking.sources import FfmpegCamera, Frame, OpenCvCamera, ffmpeg_input_args  # noqa: E402

IS_MAC = platform.system() == "Darwin"


# ---------------------------------------------------------------- utilities


@dataclass
class Mode:
    width: int
    height: int
    fps: float

    @staticmethod
    def parse(s: str) -> "Mode":
        m = re.fullmatch(r"(\d+)x(\d+)@([\d.]+)", s)
        if not m:
            raise argparse.ArgumentTypeError(f"mode must look like 1920x1200@60, got {s!r}")
        return Mode(int(m[1]), int(m[2]), float(m[3]))

    def __str__(self) -> str:
        return f"{self.width}x{self.height}@{self.fps:g}"


def run(cmd: list[str], timeout: float = 20) -> tuple[int, str]:
    """Run a command, return (exit code, stdout+stderr). Never raises for tool failures."""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except FileNotFoundError:
        return 127, f"{cmd[0]}: not found"
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"") + (e.stderr or b"")
        return 124, out.decode(errors="replace") if isinstance(out, bytes) else str(out)


class Report:
    def __init__(self, out: Path):
        self.out = out
        out.mkdir(parents=True, exist_ok=True)
        self.json_path = out / "report.json"
        self.data = json.loads(self.json_path.read_text()) if self.json_path.exists() else {}
        self.md: list[str] = []

    def put(self, key: str, value) -> None:
        self.data[key] = value
        self.json_path.write_text(json.dumps(self.data, indent=2, default=str) + "\n")

    def say(self, line: str = "") -> None:
        print(line)
        self.md.append(line)

    def flush_md(self) -> None:
        with (self.out / "report.md").open("a") as f:
            f.write("\n".join(self.md) + "\n\n")
        self.md = []


def open_camera(args, mode: Mode):
    if args.backend == "opencv":
        idx = int(re.sub(r"\D", "", str(args.device)) or 0)
        return OpenCvCamera(idx, mode.width, mode.height, mode.fps)
    return FfmpegCamera(str(args.device), mode.width, mode.height, mode.fps, args.pixel_format)


def roi(img: np.ndarray, frac: float = 0.5) -> np.ndarray:
    h, w = img.shape[:2]
    dh, dw = int(h * (1 - frac) / 2), int(w * (1 - frac) / 2)
    return img[dh:h - dh, dw:w - dw]


def luma(img: np.ndarray) -> float:
    return float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())


def channel_ratios(img: np.ndarray) -> tuple[float, float]:
    b, g, r = (float(c) for c in img.reshape(-1, 3).mean(axis=0))
    return b / max(g, 1e-6), r / max(g, 1e-6)


def grab(frames, seconds: float, stop_after: int | None = None) -> list[Frame]:
    out, end = [], time.monotonic() + seconds
    for f in frames:
        out.append(f)
        if time.monotonic() > end or (stop_after and len(out) >= stop_after):
            break
    return out


# --------------------------------------------------------------------- list


def parse_avfoundation_devices(text: str) -> list[dict]:
    devices, in_video = [], False
    for line in text.splitlines():
        if "AVFoundation video devices" in line:
            in_video = True
            continue
        if "AVFoundation audio devices" in line:
            in_video = False
        m = re.search(r"\[(\d+)\] (.+)$", line)
        if in_video and m:
            devices.append({"index": int(m[1]), "name": m[2].strip()})
    return devices


def parse_avfoundation_modes(text: str) -> dict:
    modes = [
        {"width": int(m[1]), "height": int(m[2]), "fps_min": float(m[3]), "fps_max": float(m[4])}
        for m in re.finditer(r"(\d+)x(\d+)@\[([\d.]+) ([\d.]+)\]fps", text)
    ]
    pix = []
    if "Supported pixel formats" in text:
        tail = text.split("Supported pixel formats", 1)[1]
        pix = re.findall(r"\]\s+(\w+)\s*$", tail, re.M)
    return {"modes": modes, "pixel_formats": sorted(set(pix))}


def parse_v4l2_formats(text: str) -> list[dict]:
    out, fmt, size = [], None, None
    for line in text.splitlines():
        if m := re.search(r"\[\d+\]: '(\w+)'", line):
            fmt = m[1]
        elif m := re.search(r"Size: Discrete (\d+)x(\d+)", line):
            size = (int(m[1]), int(m[2]))
        elif (m := re.search(r"\(([\d.]+) fps\)", line)) and fmt and size:
            out.append({"format": fmt, "width": size[0], "height": size[1], "fps": float(m[1])})
    return out


def cmd_list(args, rep: Report) -> None:
    rep.say(f"# Camera list ({platform.platform()})")
    info: dict = {"platform": platform.platform(), "python": sys.version.split()[0], "opencv": cv2.__version__}
    tools = {t: shutil.which(t) for t in ("ffmpeg", "ffprobe", "uvc-util", "v4l2-ctl", "lsusb")}
    info["tools"] = tools
    rep.say("Tools: " + ", ".join(f"{k}={'yes' if v else 'MISSING'}" for k, v in tools.items()))

    if IS_MAC:
        _, cams = run(["system_profiler", "SPCameraDataType"])
        _, usb = run(["system_profiler", "SPUSBDataType"])
        info["system_profiler_camera"] = cams
        info["system_profiler_usb"] = usb
        rep.say("\n## system_profiler SPCameraDataType\n```\n" + cams.strip() + "\n```")
        speeds = re.findall(r"Speed: (.+)", usb)
        rep.say(f"USB link speeds seen: {sorted(set(speeds))} (expect 'Up to 480 Mb/s' for the camera)")
        _, lst = run(["ffmpeg", "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""])
        devices = parse_avfoundation_devices(lst)
        info["avfoundation_devices"] = devices
        rep.say("\n## AVFoundation video devices")
        for d in devices:
            # Asking for an impossible size makes AVFoundation list what it supports.
            _, probe = run(["ffmpeg", "-hide_banner", "-f", "avfoundation", "-framerate", "1",
                            "-video_size", "1x1", "-i", f"{d['index']}:none"], timeout=10)
            _, probe_px = run(["ffmpeg", "-hide_banner", "-f", "avfoundation", "-pixel_format", "bogus",
                               "-i", f"{d['index']}:none"], timeout=10)
            parsed = parse_avfoundation_modes(probe + "\n" + probe_px)
            d.update(parsed)
            rep.say(f"- [{d['index']}] {d['name']}")
            for m in parsed["modes"]:
                rep.say(f"    {m['width']}x{m['height']}  {m['fps_min']:g}-{m['fps_max']:g} fps")
            if parsed["pixel_formats"]:
                rep.say(f"    pixel formats: {', '.join(parsed['pixel_formats'])}")
        if tools["uvc-util"]:
            _, uvc = run(["uvc-util", "-d"])
            info["uvc_util_devices"] = uvc
            rep.say("\n## uvc-util -d\n```\n" + uvc.strip() + "\n```")
            for idx in re.findall(r"^\s*(\d+)\s", uvc, re.M):
                _, ctrls = run(["uvc-util", "-I", idx, "-c"])
                detail = {}
                for c in ("auto-exposure-mode", "exposure-time-abs", "gain",
                          "auto-white-balance-temp", "white-balance-temp", "power-line-frequency"):
                    detail[c] = run(["uvc-util", "-I", idx, "-S", c])[1].strip()
                info.setdefault("uvc_util_controls", {})[idx] = {"list": ctrls, "detail": detail}
                rep.say(f"\nuvc-util device {idx} controls:\n```\n{ctrls.strip()}\n```")
        else:
            rep.say("\nuvc-util not found. Build it (docs/hardware.md) to test exposure/WB locking.")
    else:
        _, devs = run(["v4l2-ctl", "--list-devices"])
        info["v4l2_devices"] = devs
        rep.say("## v4l2-ctl --list-devices\n```\n" + devs.strip() + "\n```")
        for dev in sorted(set(re.findall(r"(/dev/video\d+)", devs))):
            _, fmts = run(["v4l2-ctl", "-d", dev, "--list-formats-ext"])
            _, ctrls = run(["v4l2-ctl", "-d", dev, "--list-ctrls-menus"])
            parsed = parse_v4l2_formats(fmts)
            info.setdefault("v4l2", {})[dev] = {"formats": parsed, "formats_raw": fmts, "controls": ctrls}
            rep.say(f"\n### {dev}")
            for p in parsed:
                rep.say(f"    {p['format']} {p['width']}x{p['height']} @ {p['fps']:g}")
            rep.say("```\n" + ctrls.strip() + "\n```")
        _, usbt = run(["lsusb", "-t"])
        info["lsusb_t"] = usbt
        rep.say("\n## lsusb -t (480M = USB 2.0)\n```\n" + usbt.strip() + "\n```")
    rep.put("list", info)


# ------------------------------------------------------------------ measure


def frame_stats(frames: list[Frame]) -> dict:
    t = np.array([f.t for f in frames])
    dtm = np.diff(t) * 1000
    # Duplicates: some pipelines repeat a frame to fill a requested rate.
    small = [cv2.resize(f.image, (64, 40), interpolation=cv2.INTER_AREA) for f in frames]
    dup = sum(1 for a, b in zip(small, small[1:]) if np.array_equal(a, b))
    lum = np.array([luma(roi(f.image)) for f in frames])
    elapsed = t[-1] - t[0]
    out = {
        "frames": len(frames),
        "seconds": round(float(elapsed), 3),
        "fps_measured": round((len(frames) - 1) / elapsed, 2) if elapsed > 0 else None,
        "fps_unique": round((len(frames) - 1 - dup) / elapsed, 2) if elapsed > 0 else None,
        "duplicate_frames": dup,
        "interval_ms": {
            "mean": round(float(dtm.mean()), 3), "p50": round(float(np.percentile(dtm, 50)), 3),
            "p99": round(float(np.percentile(dtm, 99)), 3), "max": round(float(dtm.max()), 3),
        },
        "gaps_over_1.5x": int((dtm > 1.5 * np.median(dtm)).sum()),
        "frame_size": list(frames[0].image.shape[1::-1]),
        "luma_mean": round(float(lum.mean()), 2),
        # Frame-to-frame brightness wobble. LED flicker at 120 Hz shows up here
        # when the exposure is not a multiple of 8.33 ms.
        "luma_flicker_pct": round(float(lum.std() / max(lum.mean(), 1e-6) * 100), 3),
    }
    if len(lum) > 16 and elapsed > 0:
        spec = np.abs(np.fft.rfft(lum - lum.mean()))
        freqs = np.fft.rfftfreq(len(lum), d=elapsed / (len(lum) - 1))
        k = int(spec[1:].argmax()) + 1
        out["luma_dominant_hz"] = round(float(freqs[k]), 2)
    return out


def cmd_measure(args, rep: Report) -> None:
    results = rep.data.get("measure", {})
    for mode in args.mode:
        rep.say(f"# Measure {mode} via {args.backend}")
        cam = open_camera(args, mode)
        try:
            it = iter(cam)
            warm = grab(it, args.warmup)  # let auto exposure and the pipeline settle
            if not warm:
                raise IOError("no frames. " + (cam.stderr_text() if hasattr(cam, "stderr_text") else ""))
            frames = grab(it, args.seconds)
        except Exception as e:  # report and continue with the next mode
            rep.say(f"FAILED: {e}")
            results[str(mode)] = {"error": str(e)}
            continue
        finally:
            cam.close()
        st = frame_stats(frames)
        if isinstance(cam, OpenCvCamera):
            st["opencv_reported"] = cam.actual_mode()
        st["requested"] = str(mode)
        st["backend"] = args.backend
        results[str(mode)] = st
        stem = f"{mode}".replace("@", "_")
        cv2.imwrite(str(rep.out / f"sample_{stem}_first.png"), frames[0].image)
        cv2.imwrite(str(rep.out / f"sample_{stem}_last.png"), frames[-1].image)
        w, h = st["frame_size"]
        size_note = "" if (w, h) == (mode.width, mode.height) else f"  ** got {w}x{h}, not the requested size **"
        rep.say(f"- frames {st['frames']} in {st['seconds']} s: **{st['fps_measured']} fps** "
                f"({st['fps_unique']} unique, {st['duplicate_frames']} duplicates){size_note}")
        iv = st["interval_ms"]
        rep.say(f"- frame interval ms: mean {iv['mean']}, p50 {iv['p50']}, p99 {iv['p99']}, max {iv['max']}; "
                f"gaps >1.5x: {st['gaps_over_1.5x']}")
        rep.say(f"- brightness {st['luma_mean']}, flicker {st['luma_flicker_pct']} % "
                f"(dominant {st.get('luma_dominant_hz', '?')} Hz)")
    rep.put("measure", results)


# ----------------------------------------------------------------- controls


class ControlRoute:
    """One way of setting controls. Methods return (accepted, readback) and never raise."""

    name = "base"

    def available(self) -> bool: return True
    def manual_exposure(self, value_100us: int): return False, None
    def gain(self, value: int): return False, None
    def manual_wb(self, kelvin: int): return False, None


class UvcUtilRoute(ControlRoute):
    name = "uvc-util"

    def __init__(self, selector: list[str]):
        self.sel = selector

    def available(self) -> bool:
        return bool(shutil.which("uvc-util"))

    def _set_get(self, control: str, value) -> tuple[bool, str | None]:
        code, out = run(["uvc-util", *self.sel, "-s", f"{control}={value}"])
        _, got = run(["uvc-util", *self.sel, "-o", control])
        return code == 0 and "error" not in out.lower(), got.strip() or None

    def manual_exposure(self, value_100us):
        ok1, mode = self._set_get("auto-exposure-mode", 1)  # UVC: 1 = manual
        ok2, val = self._set_get("exposure-time-abs", value_100us)
        return ok1 and ok2, {"auto-exposure-mode": mode, "exposure-time-abs": val}

    def gain(self, value):
        return self._set_get("gain", value)

    def manual_wb(self, kelvin):
        ok1, a = self._set_get("auto-white-balance-temp", 0)
        ok2, v = self._set_get("white-balance-temp", kelvin)
        return ok1 and ok2, {"auto-white-balance-temp": a, "white-balance-temp": v}


class V4l2Route(ControlRoute):
    name = "v4l2-ctl"

    def __init__(self, device: str):
        self.dev = device
        self.ctrls = run(["v4l2-ctl", "-d", device, "--list-ctrls"])[1] if shutil.which("v4l2-ctl") else ""

    def available(self) -> bool:
        return bool(self.ctrls)

    def _pick(self, *names: str) -> str | None:
        return next((n for n in names if re.search(rf"^\s*{n}\b", self.ctrls, re.M)), None)

    def _set_get(self, pairs: list[tuple[str | None, int]]):
        ok, got = True, {}
        for name, val in pairs:
            if not name:
                ok = False
                continue
            code, _ = run(["v4l2-ctl", "-d", self.dev, "-c", f"{name}={val}"])
            ok &= code == 0
            got[name] = run(["v4l2-ctl", "-d", self.dev, "-C", name])[1].strip()
        return ok, got

    def manual_exposure(self, value_100us):
        auto = self._pick("auto_exposure", "exposure_auto")
        exp = self._pick("exposure_time_absolute", "exposure_absolute")
        return self._set_get([(auto, 1), (exp, value_100us)])  # V4L2: 1 = manual mode

    def gain(self, value):
        return self._set_get([(self._pick("gain"), value)])

    def manual_wb(self, kelvin):
        auto = self._pick("white_balance_automatic", "white_balance_temperature_auto")
        return self._set_get([(auto, 0), (self._pick("white_balance_temperature"), kelvin)])


class OpenCvRoute(ControlRoute):
    """Only usable with --backend opencv, since it needs the open VideoCapture."""

    name = "opencv"

    def __init__(self, cam: OpenCvCamera | None):
        self.cam = cam

    def available(self) -> bool:
        return self.cam is not None

    def _set(self, prop, val):
        ok = self.cam.cap.set(prop, val)
        return bool(ok), self.cam.cap.get(prop)

    def manual_exposure(self, value_100us):
        # V4L2 maps 1 = manual, 3 = auto; AVFoundation largely ignores both.
        a = self._set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25 if IS_MAC else 1)
        e = self._set(cv2.CAP_PROP_EXPOSURE, value_100us)
        return a[0] and e[0], {"auto_exposure": a[1], "exposure": e[1]}

    def gain(self, value):
        return self._set(cv2.CAP_PROP_GAIN, value)

    def manual_wb(self, kelvin):
        a = self._set(cv2.CAP_PROP_AUTO_WB, 0)
        t = self._set(cv2.CAP_PROP_WB_TEMPERATURE, kelvin)
        return a[0] and t[0], {"auto_wb": a[1], "wb_temperature": t[1]}


def settle_and_sample(it, seconds: float = 1.0, settle: float = 0.7) -> dict:
    grab(it, settle)
    fr = grab(it, seconds)
    lum = [luma(roi(f.image)) for f in fr]
    br = [channel_ratios(roi(f.image)) for f in fr]
    return {
        "luma": round(float(np.mean(lum)), 2),
        "luma_std": round(float(np.std(lum)), 2),
        "b_over_g": round(float(np.mean([b for b, _ in br])), 4),
        "r_over_g": round(float(np.mean([r for _, r in br])), 4),
        "frames": len(fr),
    }


def scene_change_test(it, rep: Report, args) -> dict | None:
    """Ask the user to darken half the view; an auto loop would brighten the other half."""
    if args.non_interactive:
        return None
    h_ref = settle_and_sample(it, 1.5)
    input("\n>>> Cover the LEFT half of the camera's view with something dark (cloth, hand), "
          "then press Enter and hold it for 4 s... ")
    fr = grab(it, 4.0)
    input(">>> Done. Remove it and press Enter. ")

    def right_half(img):
        return img[:, img.shape[1] * 3 // 5:]

    before = grab(it, 1.0)
    lum_b = np.mean([luma(right_half(f.image)) for f in before])
    lum_c = np.mean([luma(right_half(f.image)) for f in fr[len(fr) // 2:]])  # after any loop had time to react
    rb_b = np.mean([channel_ratios(right_half(f.image)) for f in before], axis=0)
    rb_c = np.mean([channel_ratios(right_half(f.image)) for f in fr[len(fr) // 2:]], axis=0)
    out = {
        "reference": h_ref,
        "uncovered_luma_change_pct": round(float((lum_c - lum_b) / max(lum_b, 1e-6) * 100), 2),
        "uncovered_b_over_g_change_pct": round(float((rb_c[0] - rb_b[0]) / rb_b[0] * 100), 2),
        "uncovered_r_over_g_change_pct": round(float((rb_c[1] - rb_b[1]) / rb_b[1] * 100), 2),
    }
    rep.say(f"- scene-change test: uncovered side brightness {out['uncovered_luma_change_pct']:+} %, "
            f"B/G {out['uncovered_b_over_g_change_pct']:+} %, R/G {out['uncovered_r_over_g_change_pct']:+} % "
            "(near 0 = locked; a large rise = an auto loop is still running)")
    return out


def cmd_controls(args, rep: Report) -> None:
    mode = args.mode[0]
    rep.say(f"# Controls at {mode} via {args.backend}")
    cam = open_camera(args, mode)
    it = iter(cam)
    results: dict = {"mode": str(mode), "backend": args.backend}
    try:
        if not grab(it, 1.5):
            raise IOError("no frames from camera")
        results["auto_baseline"] = settle_and_sample(it)
        sel = ["-I", str(args.uvc_index)] if args.uvc_index is not None else ["-I", "0"]
        routes = [OpenCvRoute(cam if isinstance(cam, OpenCvCamera) else None),
                  UvcUtilRoute(sel) if IS_MAC else V4l2Route(str(args.device))]
        e1, e2 = args.exposure, args.exposure * 2
        for route in routes:
            r: dict = {"available": route.available()}
            results[route.name] = r
            if not r["available"]:
                rep.say(f"- {route.name}: not available")
                continue
            # Exposure: set E, then 2E, then E again. Linear sensor => brightness ~doubles.
            acc1, rb1 = route.manual_exposure(e1)
            s1 = settle_and_sample(it)
            acc2, rb2 = route.manual_exposure(e2)
            s2 = settle_and_sample(it)
            route.manual_exposure(e1)
            s3 = settle_and_sample(it)
            ratio = s2["luma"] / max(s1["luma"], 1e-6)
            exp_held = acc1 and 1.4 < ratio < 2.6 and abs(s3["luma"] - s1["luma"]) / max(s1["luma"], 1) < 0.08
            r["exposure"] = {"accepted": acc1 and acc2, "readback": [rb1, rb2], "samples": [s1, s2, s3],
                             "brightness_ratio_2x": round(ratio, 3), "held_by_pixels": bool(exp_held)}
            if s2["luma"] > 235:
                r["exposure"]["note"] = "saturated at 2x; rerun with a lower --exposure"
            # Gain at fixed exposure.
            g1 = route.gain(args.gain)
            sg1 = settle_and_sample(it)
            g2 = route.gain(args.gain * 2)
            sg2 = settle_and_sample(it)
            route.gain(args.gain)
            r["gain"] = {"accepted": g1[0] and g2[0], "readback": [g1[1], g2[1]], "samples": [sg1, sg2],
                         "brightness_ratio": round(sg2["luma"] / max(sg1["luma"], 1e-6), 3)}
            # White balance: two temperatures should move B/G and R/G in opposite directions.
            w1 = route.manual_wb(3000)
            sw1 = settle_and_sample(it)
            w2 = route.manual_wb(6500)
            sw2 = settle_and_sample(it)
            route.manual_wb(args.wb)
            sw3 = settle_and_sample(it)
            moved = abs(sw2["b_over_g"] - sw1["b_over_g"]) > 0.03 or abs(sw2["r_over_g"] - sw1["r_over_g"]) > 0.03
            r["white_balance"] = {"accepted": w1[0] and w2[0], "readback": [w1[1], w2[1]],
                                  "samples": [sw1, sw2, sw3], "responds_by_pixels": bool(moved)}
            rep.say(f"- {route.name}: exposure accepted={acc1 and acc2}, 2x brightness ratio {ratio:.2f}, "
                    f"held by pixels: **{exp_held}**; gain ratio {r['gain']['brightness_ratio']}; "
                    f"WB responds by pixels: **{moved}**")
            rep.say(f"    readbacks: exposure {rb1} / {rb2}; gain {g1[1]} / {g2[1]}; wb {w1[1]} / {w2[1]}")
            # Leave the final settings applied, then test whether they hold under a scene change.
            route.manual_exposure(e1)
            route.gain(args.gain)
            route.manual_wb(args.wb)
            r["scene_change"] = scene_change_test(it, rep, args)
        # Do settings survive the stream being closed and reopened? On macOS
        # AVFoundation sometimes resets UVC controls when a session starts.
        cam.close()
        cam = open_camera(args, mode)
        it = iter(cam)
        grab(it, 1.5)
        results["after_reopen"] = settle_and_sample(it)
        locked = next((results[r.name]["exposure"]["samples"][0]["luma"] for r in routes
                       if "exposure" in results.get(r.name, {})), None)
        results["after_reopen"]["locked_luma_before"] = locked
        rep.say(f"- after closing and reopening the stream: brightness {results['after_reopen']['luma']} "
                f"(with the manual settings it was {locked}). A big difference means settings reset on open.")
    except Exception as e:
        rep.say(f"FAILED: {e}")
        results["error"] = str(e)
    finally:
        cam.close()
    rep.put("controls", results)


# ------------------------------------------------------------------- record


def cmd_record(args, rep: Report) -> None:
    mode = args.mode[0]
    clip_dir = Path(args.clips_dir)
    clip_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"{args.name}_{stamp}" if args.name else f"clip_{stamp}"
    rep.say(f"# Record {args.seconds} s at {mode} -> {clip_dir / name}")
    meta = {"mode": str(mode), "backend": args.backend, "device": str(args.device),
            "seconds": args.seconds, "notes": args.notes, "recorded": stamp}

    if args.backend == "ffmpeg":
        path = clip_dir / f"{name}.mkv"
        codec = args.codec
        if codec == "auto":
            # macOS: AVFoundation hands over decoded frames, so encode in hardware at a
            # high bitrate (small enough to keep, sharp enough to track).
            # Linux: keep the camera's MJPEG bytes untouched.
            codec = "h264_videotoolbox" if IS_MAC else "copy"
        enc = {
            "h264_videotoolbox": ["-c:v", "h264_videotoolbox", "-b:v", "60M", "-pix_fmt", "yuv420p"],
            "libx264": ["-c:v", "libx264", "-crf", "12", "-preset", "veryfast", "-pix_fmt", "yuv420p"],
            "mjpeg": ["-c:v", "mjpeg", "-q:v", "2", "-pix_fmt", "yuvj422p"],
            "copy": ["-c:v", "copy"],
        }[codec]
        meta["codec"] = codec
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "warning", "-y",
               *ffmpeg_input_args(str(args.device), mode.width, mode.height, mode.fps, args.pixel_format),
               "-t", str(args.seconds), "-fps_mode", "passthrough", *enc, str(path)]
        code, out = run(cmd, timeout=args.seconds + 30)
        meta["ffmpeg_cmd"] = cmd
        if code != 0:
            rep.say(f"FAILED ({code}):\n```\n{out[-2000:]}\n```")
            meta["error"] = out[-2000:]
            rep.put(f"record:{name}", meta)
            return
        _, ts = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                     "packet=pts_time", "-of", "csv=p=0", str(path)], timeout=120)
        t = sorted(float(x) for x in ts.split() if re.fullmatch(r"[\d.]+", x))
    else:
        path = clip_dir / f"{name}.avi"
        cam = open_camera(args, mode)
        try:
            frames_it = iter(cam)
            first = next(frames_it)
            h, w = first.image.shape[:2]
            vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), mode.fps, (w, h))
            t, end = [first.t], first.t + args.seconds
            vw.write(first.image)
            for f in frames_it:
                vw.write(f.image)
                t.append(f.t)
                if f.t > end:
                    break
            vw.release()
        finally:
            cam.close()
    if t:
        t0 = t[0]
        path.with_suffix(".timestamps.csv").write_text("\n".join(f"{x - t0:.6f}" for x in t) + "\n")
        meta["frames"] = len(t)
        meta["fps_in_file"] = round((len(t) - 1) / (t[-1] - t0), 2) if t[-1] > t0 else None
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    cap = cv2.VideoCapture(str(path))
    for k, pos in enumerate((0.1, 0.5, 0.9)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(pos * max(meta.get("frames", 1) - 1, 0)))
        ok, img = cap.read()
        if ok:
            cv2.imwrite(str(rep.out / f"{name}_frame{k}.png"), img)
    cap.release()
    rep.say(f"- wrote {path} ({path.stat().st_size / 1e6:.1f} MB), {meta.get('frames')} frames, "
            f"{meta.get('fps_in_file')} fps by timestamps")
    rep.put(f"record:{name}", meta)


# --------------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["list", "measure", "controls", "record", "all"])
    ap.add_argument("--device", default="0", help="AVFoundation index/name (macOS) or /dev/videoN (Linux)")
    ap.add_argument("--mode", type=Mode.parse, action="append",
                    help="WxH@fps, repeatable (default 1920x1200@60)")
    ap.add_argument("--backend", choices=["ffmpeg", "opencv"], default="ffmpeg")
    ap.add_argument("--pixel-format", help="ffmpeg pixel format (macOS: e.g. uyvy422, nv12; Linux: mjpeg)")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--warmup", type=float, default=2.0)
    ap.add_argument("--exposure", type=int, default=40,
                    help="manual exposure in UVC units of 100 us (40 = 4 ms)")
    ap.add_argument("--gain", type=int, default=16)
    ap.add_argument("--wb", type=int, default=4500, help="white balance to leave set, kelvin")
    ap.add_argument("--uvc-index", type=int, help="uvc-util device index (see 'list'); default 0")
    ap.add_argument("--non-interactive", action="store_true", help="skip the cover-the-view test")
    ap.add_argument("--name", help="clip name prefix for 'record'")
    ap.add_argument("--notes", default="", help="free text stored with the clip")
    ap.add_argument("--codec", choices=["auto", "h264_videotoolbox", "libx264", "mjpeg", "copy"], default="auto",
                    help="encoder for 'record' with the ffmpeg backend")
    ap.add_argument("--clips-dir", default="data/clips")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    args.mode = args.mode or [Mode(1920, 1200, 60)]
    if args.backend == "ffmpeg" and not shutil.which("ffmpeg"):
        sys.exit("ffmpeg not found. Install it (brew install ffmpeg) or use --backend opencv.")

    out = args.out or Path("captures") / f"bringup-{dt.datetime.now():%Y%m%d-%H%M%S}"
    rep = Report(out)
    steps = {"list": [cmd_list], "measure": [cmd_measure], "controls": [cmd_controls],
             "record": [cmd_record], "all": [cmd_list, cmd_measure, cmd_controls, cmd_record]}[args.command]
    for step in steps:
        step(args, rep)
        rep.flush_md()
    print(f"\nReport: {out / 'report.md'}")


if __name__ == "__main__":
    main()
