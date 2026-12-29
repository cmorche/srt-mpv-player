#!/usr/bin/env python3
"""
srt-mpv-live3d — Live 2D-to-3D Full-SBS player & exporter (Depth-Anything-V2-Small ONNX + GLSL 330 stereo warp).

Pipeline:
1. libmpv renders the 2D video at full native framerate into an offscreen QOpenGLFramebufferObject.
2. When the background DepthWorker is idle, paintGL() downscales the current video FBO into a
   tiny capture FBO (default 252x140) and reads back RGB (~105 KB) so depth is always computed
   from the exact frame on screen (works across seeks, pauses, and any codec with zero ffmpeg pipe).
3. DepthWorker runs Depth-Anything-V2-Small (int8 ONNX) with multi-GPU provider auto-selection
   (CUDA, DirectML, ROCm, MIGraphX, OpenVINO, or CPU) and scene-cut-aware temporal EMA smoothing.
4. A GLSL 330 multi-step stereo disparity shader warps the full-res video texture into Left and Right
   Full-SBS halves (3840x1080 ready for XR glasses like RayNeo Air 3S).
5. Optional ExportWorker renders the full video to a hardware-accelerated (NVENC/AMF/QSV/libx264)
   Full-SBS 3D MP4 using the same depth & multi-step stereo warp pipeline.
"""
import argparse
import json
import locale
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

if os.environ.get("WAYLAND_DISPLAY") and not os.environ.get("QT_QPA_PLATFORM"):
    os.environ["QT_QPA_PLATFORM"] = "wayland"

if sys.platform == "win32":
    _base = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
    os.environ["PATH"] = os.pathsep.join([str(_base), str(_base.parent), os.environ.get("PATH", "")])

import numpy as np
import onnxruntime as ort
from OpenGL import GL as gl
from PyQt6.QtCore import QByteArray, QRect, QSize, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import (
    QCloseEvent,
    QColor,
    QDragEnterEvent,
    QDragMoveEvent,
    QDropEvent,
    QFont,
    QKeySequence,
    QMouseEvent,
    QOpenGLContext,
    QPainter,
    QPaintEvent,
    QPen,
    QResizeEvent,
    QShortcut,
    QShowEvent,
    QSurfaceFormat,
)
from PyQt6.QtOpenGL import (
    QOpenGLFramebufferObject,
    QOpenGLFramebufferObjectFormat,
    QOpenGLShader,
    QOpenGLShaderProgram,
    QOpenGLVertexArrayObject,
)
from PyQt6.QtOpenGLWidgets import QOpenGLWidget
from PyQt6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

try:
    import mpv
except (ImportError, OSError) as exc:
    hint = (
        "Ensure libmpv-2.dll (or mpv-2.dll) is next to this script or on PATH, and pip install python-mpv."
        if sys.platform == "win32"
        else "Install libmpv and python-mpv."
    )
    sys.stderr.write(f"Failed to load python-mpv / libmpv ({exc}). {hint}\n")
    sys.exit(1)

_SUBPROC_FLAGS = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v", ".ts", ".flv", ".wmv", ".mpg", ".mpeg"}
DEFAULT_MODEL_PATH = Path.home() / ".cache" / "srt-mpv-player" / "models" / "depth_anything_v2_small_q8.onnx"
BENCH_CACHE_PATH = Path.home() / ".cache" / "srt-mpv-player" / "live3d_bench.json"
CALIBRATION_TIERS: tuple[tuple[int, int], ...] = (
    (252, 140),
    (308, 168),
    (392, 224),
    (518, 294),
    (672, 378),
)

_PROVIDER_LABELS: dict[str, str] = {
    "CUDAExecutionProvider": "CUDA",
    "DmlExecutionProvider": "DirectML",
    "ROCMExecutionProvider": "ROCm",
    "MIGraphXExecutionProvider": "MIGraphX",
    "OpenVINOExecutionProvider": "OpenVINO",
    "CPUExecutionProvider": "CPU",
}

VERT_SHADER_SRC = """#version 330 core
out vec2 v_uv;
void main() {
    vec2 pos[4] = vec2[](
        vec2(-1.0, -1.0),
        vec2( 1.0, -1.0),
        vec2(-1.0,  1.0),
        vec2( 1.0,  1.0)
    );
    vec2 uv[4] = vec2[](
        vec2(0.0, 0.0),
        vec2(1.0, 0.0),
        vec2(0.0, 1.0),
        vec2(1.0, 1.0)
    );
    gl_Position = vec4(pos[gl_VertexID], 0.0, 1.0);
    v_uv = uv[gl_VertexID];
}
"""

FRAG_SHADER_SRC = """#version 330 core
in vec2 v_uv;
out vec4 frag_color;

uniform sampler2D u_video;
uniform sampler2D u_depth;
uniform int u_mode;          // 0 = 3D SBS, 1 = Depth Map, 2 = 2D Original
uniform float u_eye;         // -1.0 = Left eye, +1.0 = Right eye
uniform float u_strength;    // max horizontal shift in UV space (e.g. 0.022)
uniform float u_convergence; // zero-parallax depth plane [0..1] (e.g. 0.45)

float sample_smooth_depth(vec2 uv) {
    vec2 texel = 1.0 / vec2(textureSize(u_depth, 0));
    float c = texture(u_depth, uv).r * 0.40;
    c += texture(u_depth, uv + vec2( texel.x, 0.0)).r * 0.15;
    c += texture(u_depth, uv + vec2(-texel.x, 0.0)).r * 0.15;
    c += texture(u_depth, uv + vec2(0.0,  texel.y)).r * 0.15;
    c += texture(u_depth, uv + vec2(0.0, -texel.y)).r * 0.15;
    return c;
}

vec3 depth_heatmap(float d) {
    vec3 c0 = vec3(0.05, 0.10, 0.28);
    vec3 c1 = vec3(0.10, 0.65, 0.85);
    vec3 c2 = vec3(0.95, 0.72, 0.20);
    vec3 c3 = vec3(0.98, 0.98, 0.98);
    if (d < 0.33) return mix(c0, c1, d / 0.33);
    if (d < 0.66) return mix(c1, c2, (d - 0.33) / 0.33);
    return mix(c2, c3, (d - 0.66) / 0.34);
}

void main() {
    if (u_mode == 2) {
        frag_color = texture(u_video, v_uv);
        return;
    }
    if (u_mode == 1) {
        float d = sample_smooth_depth(v_uv);
        frag_color = vec4(depth_heatmap(d), 1.0);
        return;
    }

    float best_d = 0.0;
    const int STEPS = 8;
    for (int i = 0; i <= STEPS; i++) {
        float t = float(i) / float(STEPS);
        float probe_shift = u_eye * u_strength * (t - u_convergence);
        vec2 cand_uv = vec2(clamp(v_uv.x - probe_shift, 0.0, 1.0), v_uv.y);
        float d = sample_smooth_depth(cand_uv);
        if (d >= best_d && abs(d - t) < 0.22) {
            best_d = d;
        }
    }
    float final_shift = u_eye * u_strength * (best_d - u_convergence);
    vec2 final_uv = vec2(clamp(v_uv.x - final_shift, 0.0, 1.0), v_uv.y);
    frag_color = texture(u_video, final_uv);
}
"""


def fmt_time(sec: float | None) -> str:
    if sec is None or sec < 0:
        return "00:00"
    total = int(round(sec))
    m, s = divmod(total, 60)
    h, m = divmod(m, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def select_ort_providers(device_pref: str = "auto") -> list[str]:
    available = ort.get_available_providers()
    pref = (device_pref or "auto").lower()
    mapping = {
        "cuda": ["CUDAExecutionProvider"],
        "dml": ["DmlExecutionProvider"],
        "rocm": ["ROCMExecutionProvider", "MIGraphXExecutionProvider"],
        "openvino": ["OpenVINOExecutionProvider"],
        "cpu": ["CPUExecutionProvider"],
    }
    if pref in mapping:
        chosen = [p for p in mapping[pref] if p in available]
    else:
        priority = [
            "CUDAExecutionProvider",
            "DmlExecutionProvider",
            "ROCMExecutionProvider",
            "MIGraphXExecutionProvider",
            "OpenVINOExecutionProvider",
        ]
        chosen = [p for p in priority if p in available]
    if "CPUExecutionProvider" not in chosen:
        chosen.append("CPUExecutionProvider")
    return chosen


def create_depth_session(model_path: Path, device_pref: str = "auto") -> tuple[ort.InferenceSession, str]:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    providers = select_ort_providers(device_pref)
    try:
        sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=providers)
    except Exception:
        sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
    active = sess.get_providers()
    first = active[0] if active else "CPUExecutionProvider"
    return sess, _PROVIDER_LABELS.get(first, first)


def bilinear_resize_rgb(img: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """Pure-NumPy bilinear resize for (H, W, 3) uint8 -> (out_h, out_w, 3) uint8."""
    in_h, in_w = img.shape[:2]
    if in_h == out_h and in_w == out_w:
        return img
    ys = np.linspace(0.0, max(0, in_h - 1), out_h, dtype=np.float32)
    xs = np.linspace(0.0, max(0, in_w - 1), out_w, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, in_h - 1)
    x1 = np.minimum(x0 + 1, in_w - 1)
    wy = (ys - y0)[:, None, None]
    wx = (xs - x0)[None, :, None]
    top = img[y0[:, None], x0[None, :]] * (1.0 - wx) + img[y0[:, None], x1[None, :]] * wx
    bot = img[y1[:, None], x0[None, :]] * (1.0 - wx) + img[y1[:, None], x1[None, :]] * wx
    out = top * (1.0 - wy) + bot * wy
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def bilinear_resize_gray(img: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """Pure-NumPy bilinear resize for (H, W) float32 -> (out_h, out_w) float32."""
    in_h, in_w = img.shape[:2]
    if in_h == out_h and in_w == out_w:
        return img
    ys = np.linspace(0.0, max(0, in_h - 1), out_h, dtype=np.float32)
    xs = np.linspace(0.0, max(0, in_w - 1), out_w, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, in_h - 1)
    x1 = np.minimum(x0 + 1, in_w - 1)
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]
    top = img[y0[:, None], x0[None, :]] * (1.0 - wx) + img[y0[:, None], x1[None, :]] * wx
    bot = img[y1[:, None], x0[None, :]] * (1.0 - wx) + img[y1[:, None], x1[None, :]] * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)


def warp_full_sbs_frame(
    rgb_td: np.ndarray,
    depth_td: np.ndarray,
    strength: float,
    convergence: float,
) -> np.ndarray:
    """Vectorized 8-step reverse-parallax stereo warp matching FRAG_SHADER_SRC -> (H, 2*W, 3) uint8."""
    h, w = rgb_td.shape[:2]
    d_full = bilinear_resize_gray(depth_td, w, h)
    # Light 5-tap depth smoothing matching sample_smooth_depth
    d_pad = np.pad(d_full, 1, mode="edge")
    d_smooth = (
        d_full * 0.40
        + d_pad[1:-1, 2:] * 0.15
        + d_pad[1:-1, :-2] * 0.15
        + d_pad[2:, 1:-1] * 0.15
        + d_pad[:-2, 1:-1] * 0.15
    )

    x_norm = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    y_idx = np.arange(h, dtype=np.int32)[:, None]
    steps = np.linspace(0.0, 1.0, 9, dtype=np.float32)
    eyes: list[np.ndarray] = []

    for eye_sign in (-1.0, 1.0):
        best_d = np.zeros((h, w), dtype=np.float32)
        for t in steps:
            probe_shift = eye_sign * strength * (t - convergence)
            cand_u = np.clip(x_norm - probe_shift, 0.0, 1.0)
            cand_x = np.clip(np.rint(cand_u * (w - 1)).astype(np.int32), 0, w - 1)
            d_cand = d_smooth[y_idx, cand_x]
            mask = (d_cand >= best_d) & (np.abs(d_cand - t) < 0.22)
            best_d = np.where(mask, d_cand, best_d)

        final_shift = eye_sign * strength * (best_d - convergence)
        final_u = np.clip(x_norm - final_shift, 0.0, 1.0)
        fx = final_u * (w - 1)
        x0 = np.floor(fx).astype(np.int32)
        x1 = np.minimum(x0 + 1, w - 1)
        wx = (fx - x0)[:, :, None]
        eye_rgb = rgb_td[y_idx, x0] * (1.0 - wx) + rgb_td[y_idx, x1] * wx
        eyes.append(np.clip(eye_rgb + 0.5, 0, 255).astype(np.uint8))

    return np.ascontiguousarray(np.concatenate(eyes, axis=1))


def detect_best_video_encoder(ffmpeg_bin: str) -> tuple[str, list[str]]:
    """Prefer HEVC/H.265 (with hvc1 tag for MP4 compatibility), falling back to H.264."""
    candidates = [
        ("hevc_nvenc", ["-preset", "p4", "-cq", "21", "-pix_fmt", "yuv420p", "-tag:v", "hvc1"]),
        ("hevc_amf", ["-quality", "balanced", "-qp_i", "21", "-qp_p", "23", "-pix_fmt", "yuv420p", "-tag:v", "hvc1"]),
        ("hevc_qsv", ["-global_quality", "22", "-pix_fmt", "yuv420p", "-tag:v", "hvc1"]),
        ("libx265", ["-crf", "22", "-preset", "medium", "-pix_fmt", "yuv420p", "-tag:v", "hvc1"]),
        ("h264_nvenc", ["-preset", "p4", "-cq", "19", "-pix_fmt", "yuv420p"]),
        ("h264_amf", ["-quality", "balanced", "-qp_i", "19", "-qp_p", "21", "-pix_fmt", "yuv420p"]),
        ("h264_qsv", ["-global_quality", "20", "-pix_fmt", "yuv420p"]),
        ("libx264", ["-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p"]),
    ]
    for enc, args in candidates:
        cmd = [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=black:s=256x144:d=0.04",
            "-frames:v",
            "1",
            "-c:v",
            enc,
            *args,
            "-f",
            "null",
            "-",
        ]
        try:
            res = subprocess.run(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=6.0,
                creationflags=_SUBPROC_FLAGS,
            )
            if res.returncode == 0:
                return enc, args
        except (OSError, subprocess.SubprocessError):
            continue
    return "libx264", ["-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p"]


def load_cached_benchmark(model_path: Path, device_pref: str = "auto") -> dict | None:
    if not BENCH_CACHE_PATH.is_file():
        return None
    try:
        data = json.loads(BENCH_CACHE_PATH.read_text(encoding="utf-8"))
        if data.get("model") != model_path.name:
            return None
        top_prov = select_ort_providers(device_pref)[0]
        expected_lbl = _PROVIDER_LABELS.get(top_prov, top_prov)
        if str(data.get("provider", "")) != expected_lbl:
            return None
        rec = data.get("recommended")
        if isinstance(rec, list) and len(rec) == 2:
            return data
    except (OSError, ValueError, TypeError):
        pass
    return None


def benchmark_depth_resolutions(
    model_path: Path,
    device_pref: str = "auto",
    target_fps: float = 15.0,
    progress_cb=None,
) -> dict:
    """Progressive early-exit stress test: step up depth resolution until FPS drops below target."""
    sess, provider_lbl = create_depth_session(model_path, device_pref)
    inp_name = sess.get_inputs()[0].name
    results: list[dict] = []
    rec_w, rec_h = CALIBRATION_TIERS[0]
    rec_fps = 0.0

    for w, h in CALIBRATION_TIERS:
        if progress_cb is not None:
            progress_cb(f"Calibrating ({provider_lbl}): testing {w}x{h}...")
        x = np.random.randn(1, 3, h, w).astype(np.float32)
        # 1 warmup + 3 timed runs
        sess.run(None, {inp_name: x})
        t0 = time.perf_counter()
        for _ in range(3):
            sess.run(None, {inp_name: x})
        avg_s = max(1e-5, (time.perf_counter() - t0) / 3.0)
        fps = 1.0 / avg_s
        results.append({"width": w, "height": h, "fps": round(fps, 2), "ms": round(avg_s * 1000.0, 1)})
        if fps >= target_fps:
            rec_w, rec_h, rec_fps = w, h, fps
        else:
            if rec_fps == 0.0:
                rec_w, rec_h, rec_fps = w, h, fps
            break

    ffmpeg_bin = shutil.which("ffmpeg")
    enc_name = detect_best_video_encoder(ffmpeg_bin)[0] if ffmpeg_bin else "libx265"
    payload = {
        "provider": provider_lbl,
        "encoder": enc_name,
        "model": model_path.name,
        "target_fps": target_fps,
        "recommended": [rec_w, rec_h],
        "recommended_fps": round(rec_fps, 2),
        "tiers": results,
    }
    try:
        BENCH_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        BENCH_CACHE_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except OSError:
        pass
    return payload


class CalibrateWorker(QThread):
    status = pyqtSignal(str)
    done = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(self, model_path: Path, device_pref: str = "auto", target_fps: float = 15.0) -> None:
        super().__init__()
        self._model_path = model_path
        self._device_pref = device_pref
        self._target_fps = target_fps

    def run(self) -> None:
        if not self._model_path.is_file():
            self.failed.emit(f"Depth model not found: {self._model_path}")
            return
        try:
            res = benchmark_depth_resolutions(
                self._model_path,
                device_pref=self._device_pref,
                target_fps=self._target_fps,
                progress_cb=self.status.emit,
            )
            self.done.emit(res)
        except Exception as exc:
            self.failed.emit(f"Calibration failed: {exc}")


class DepthWorker(QThread):
    """Runs Depth-Anything-V2-Small ONNX asynchronously with scene-cut-aware EMA smoothing."""

    depth_ready = pyqtSignal(bytes, int, int, float)  # raw uint8 bytes, w, h, fps
    provider_ready = pyqtSignal(str)
    status_msg = pyqtSignal(str)

    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

    def __init__(self, model_path: Path, device_pref: str = "auto") -> None:
        super().__init__()
        self._model_path = model_path
        self._device_pref = device_pref
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._stop = False
        self._pending: tuple[bytes, int, int] | None = None
        self._busy = False
        self._paused = False
        self._prev_depth: np.ndarray | None = None
        self._prev_rgb_mean: np.ndarray | None = None

    def set_paused(self, paused: bool) -> None:
        with self._lock:
            self._paused = bool(paused)
            if self._paused:
                self._pending = None

    def is_idle(self) -> bool:
        with self._lock:
            return not self._paused and not self._busy and self._pending is None

    def submit_frame(self, rgb_bytes: bytes, w: int, h: int) -> bool:
        with self._lock:
            if self._paused or self._busy:
                return False
            self._pending = (rgb_bytes, w, h)
            self._busy = True
            self._event.set()
            return True

    def stop_worker(self) -> None:
        self._stop = True
        self._event.set()

    def run(self) -> None:
        if not self._model_path.is_file():
            self.status_msg.emit(f"Depth model not found: {self._model_path}")
            return
        try:
            sess, provider_lbl = create_depth_session(self._model_path, self._device_pref)
            inp_name = sess.get_inputs()[0].name
            self.provider_ready.emit(provider_lbl)
            self.status_msg.emit(f"Live Depth-Anything-V2-Small ready ({provider_lbl})")
        except Exception as exc:
            self.status_msg.emit(f"ONNX init failed: {exc}")
            return

        while not self._stop:
            self._event.wait(timeout=0.2)
            self._event.clear()
            if self._stop:
                break
            with self._lock:
                item = self._pending
                self._pending = None
            if item is None:
                continue

            rgb_bytes, w, h = item
            t0 = time.perf_counter()
            try:
                arr = np.frombuffer(rgb_bytes, dtype=np.uint8).reshape(h, w, 3)
                arr_td = arr[::-1, :, :]
                rgb_f = arr_td.astype(np.float32) * (1.0 / 255.0)
                chw = np.transpose(rgb_f, (2, 0, 1))[None, :, :, :]
                inp = (chw - self.MEAN) / self.STD

                out = sess.run(None, {inp_name: inp})[0]
                depth = out[0].astype(np.float32)
                depth = depth[::-1, :]

                lo = float(np.percentile(depth, 2))
                hi = float(np.percentile(depth, 98))
                span = max(1e-5, hi - lo)
                norm = np.clip((depth - lo) / span, 0.0, 1.0)

                cur_mean = rgb_f.mean(axis=(0, 1))
                if (
                    self._prev_depth is not None
                    and self._prev_depth.shape == norm.shape
                    and self._prev_rgb_mean is not None
                    and float(np.abs(cur_mean - self._prev_rgb_mean).mean()) < 0.08
                ):
                    norm = 0.55 * norm + 0.45 * self._prev_depth
                self._prev_depth = norm
                self._prev_rgb_mean = cur_mean

                u8 = np.ascontiguousarray(np.clip(norm * 255.0, 0, 255).astype(np.uint8))
                dt = max(1e-4, time.perf_counter() - t0)
                self.depth_ready.emit(u8.tobytes(), int(u8.shape[1]), int(u8.shape[0]), 1.0 / dt)
            except Exception as exc:
                self.status_msg.emit(f"Depth error: {exc}")
            finally:
                with self._lock:
                    self._busy = False


class ExportWorker(QThread):
    """Renders an entire 2D video into a Full-SBS 3D MP4 using ONNX depth + hardware H.264 encode."""

    progress = pyqtSignal(int, int, float, str)  # done, total, fps, encoder
    finished_ok = pyqtSignal(str, str)           # out_path, encoder
    failed = pyqtSignal(str)

    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

    def __init__(
        self,
        src_path: Path,
        out_path: Path,
        model_path: Path,
        device_pref: str,
        depth_w: int,
        depth_h: int,
        strength: float,
        convergence: float,
        fallback_w: int = 0,
        fallback_h: int = 0,
        fallback_fps: float = 30.0,
        fallback_dur: float = 0.0,
    ) -> None:
        super().__init__()
        self.src_path = src_path
        self.out_path = out_path
        self.model_path = model_path
        self.device_pref = device_pref
        self.depth_w = max(140, (depth_w // 14) * 14)
        self.depth_h = max(84, (depth_h // 14) * 14)
        self.strength = strength
        self.convergence = convergence
        self.fallback_w = fallback_w
        self.fallback_h = fallback_h
        self.fallback_fps = fallback_fps
        self.fallback_dur = fallback_dur
        self._cancel_event = threading.Event()
        self._dec_proc: subprocess.Popen | None = None
        self._enc_proc: subprocess.Popen | None = None

    def cancel(self) -> None:
        self._cancel_event.set()
        for proc in (self._dec_proc, self._enc_proc):
            if proc is not None:
                try:
                    proc.terminate()
                except OSError:
                    pass

    def _probe_video(self, ffprobe_bin: str | None) -> tuple[int, int, float, int]:
        w, h, fps, dur = self.fallback_w, self.fallback_h, self.fallback_fps, self.fallback_dur
        total_frames = 0
        if ffprobe_bin:
            try:
                res = subprocess.run(
                    [
                        ffprobe_bin,
                        "-v",
                        "error",
                        "-select_streams",
                        "v:0",
                        "-show_entries",
                        "stream=width,height,r_frame_rate,nb_frames,duration",
                        "-show_entries",
                        "format=duration",
                        "-of",
                        "json",
                        str(self.src_path),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    timeout=8.0,
                    creationflags=_SUBPROC_FLAGS,
                )
                if res.returncode == 0 and res.stdout:
                    info = json.loads(res.stdout)
                    streams = info.get("streams") or []
                    if streams:
                        st = streams[0]
                        w = int(st.get("width") or w or 0)
                        h = int(st.get("height") or h or 0)
                        rfr = str(st.get("r_frame_rate") or "")
                        if "/" in rfr:
                            num, den = rfr.split("/", 1)
                            if float(den) > 0:
                                fps = float(num) / float(den)
                        elif rfr:
                            fps = float(rfr)
                        nb = str(st.get("nb_frames") or "")
                        if nb.isdigit():
                            total_frames = int(nb)
                        dur = float(st.get("duration") or (info.get("format") or {}).get("duration") or dur or 0.0)
            except Exception:
                pass
        w = max(2, w - (w % 2))
        h = max(2, h - (h % 2))
        if total_frames <= 0 and dur > 0 and fps > 0:
            total_frames = max(1, int(round(dur * fps)))
        return w, h, max(1.0, fps), total_frames

    def run(self) -> None:
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            self.failed.emit("ffmpeg not found on PATH")
            return
        if not self.model_path.is_file():
            self.failed.emit(f"Depth model not found: {self.model_path}")
            return

        ffprobe_bin = shutil.which("ffprobe")
        w, h, fps, total_frames = self._probe_video(ffprobe_bin)
        if w < 2 or h < 2:
            self.failed.emit("Could not determine video dimensions")
            return

        try:
            sess, provider_lbl = create_depth_session(self.model_path, self.device_pref)
            inp_name = sess.get_inputs()[0].name
        except Exception as exc:
            self.failed.emit(f"ONNX init failed: {exc}")
            return

        enc, enc_args = detect_best_video_encoder(ffmpeg_bin)
        enc_label = f"{enc} + {provider_lbl}"

        dec_cmd = [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(self.src_path),
            "-vf",
            f"scale={w}:{h}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
        enc_cmd = [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w * 2}x{h}",
            "-r",
            f"{fps:.6f}",
            "-i",
            "-",
            "-i",
            str(self.src_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a?",
            "-c:v",
            enc,
            *enc_args,
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            "-y",
            str(self.out_path),
        ]

        frame_bytes = w * h * 3
        prev_depth: np.ndarray | None = None
        prev_rgb_mean: np.ndarray | None = None
        done = 0
        t_start = time.perf_counter()

        try:
            self._dec_proc = subprocess.Popen(
                dec_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_SUBPROC_FLAGS
            )
            self._enc_proc = subprocess.Popen(
                enc_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, creationflags=_SUBPROC_FLAGS
            )
            assert self._dec_proc.stdout is not None and self._enc_proc.stdin is not None

            while not self._cancel_event.is_set():
                buf = self._dec_proc.stdout.read(frame_bytes)
                if not buf or len(buf) < frame_bytes:
                    break
                rgb_td = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3)
                small = bilinear_resize_rgb(rgb_td, self.depth_w, self.depth_h)
                rgb_f = small.astype(np.float32) * (1.0 / 255.0)
                chw = np.transpose(rgb_f, (2, 0, 1))[None, :, :, :]
                inp = (chw - self.MEAN) / self.STD

                depth = sess.run(None, {inp_name: inp})[0][0].astype(np.float32)
                lo = float(np.percentile(depth, 2))
                hi = float(np.percentile(depth, 98))
                norm = np.clip((depth - lo) / max(1e-5, hi - lo), 0.0, 1.0)

                cur_mean = rgb_f.mean(axis=(0, 1))
                if (
                    prev_depth is not None
                    and prev_depth.shape == norm.shape
                    and prev_rgb_mean is not None
                    and float(np.abs(cur_mean - prev_rgb_mean).mean()) < 0.08
                ):
                    norm = 0.55 * norm + 0.45 * prev_depth
                prev_depth = norm
                prev_rgb_mean = cur_mean

                sbs_frame = warp_full_sbs_frame(rgb_td, norm, self.strength, self.convergence)
                self._enc_proc.stdin.write(sbs_frame.tobytes())
                done += 1

                if done == 1 or done % 5 == 0:
                    elapsed = max(1e-3, time.perf_counter() - t_start)
                    self.progress.emit(done, total_frames, done / elapsed, enc_label)

            self._enc_proc.stdin.close()
            enc_rc = self._enc_proc.wait()
            dec_rc = self._dec_proc.wait()

            if self._cancel_event.is_set():
                if self.out_path.exists():
                    self.out_path.unlink(missing_ok=True)
                self.failed.emit("Export cancelled")
                return
            if enc_rc != 0 or dec_rc != 0:
                err = ""
                if self._enc_proc.stderr is not None:
                    err = self._enc_proc.stderr.read().decode("utf-8", errors="ignore").strip()
                self.failed.emit(f"Export failed (enc={enc_rc}, dec={dec_rc}): {err or 'ffmpeg error'}")
                return

            self.finished_ok.emit(str(self.out_path), enc_label)
        except Exception as exc:
            if self.out_path.exists():
                self.out_path.unlink(missing_ok=True)
            self.failed.emit(f"Export error: {exc}")
        finally:
            for p in (self._dec_proc, self._enc_proc):
                if p is not None and p.poll() is None:
                    try:
                        p.kill()
                        p.wait(timeout=1.0)
                    except Exception:
                        pass
            self._dec_proc = None
            self._enc_proc = None


class HudOverlay(QWidget):
    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.hud_text: str = ""
        self.sbs_mode: bool = True

    def paintEvent(self, _event: QPaintEvent) -> None:
        if not self.hud_text:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        font = QFont("monospace", 11)
        font.setStyleHint(QFont.StyleHint.Monospace)
        font.setBold(True)
        painter.setFont(font)
        fm = painter.fontMetrics()
        tw = fm.horizontalAdvance(self.hud_text) + 24
        th = fm.height() + 12
        w = self.width()
        half_w = w // 2
        centers = (half_w // 2, half_w + (w - half_w) // 2) if self.sbs_mode else (w // 2,)
        for cx in centers:
            rect = QRect(cx - tw // 2, 18, tw, th)
            painter.setBrush(QColor(12, 15, 22, 215))
            painter.setPen(QPen(QColor(56, 189, 248, 190), 1.2))
            painter.drawRoundedRect(rect, 7, 7)
            painter.setPen(QColor("#e0f2fe"))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, self.hud_text)
        painter.end()


class Live3DGLView(QOpenGLWidget):
    _mpv_frame_ready = pyqtSignal()
    gl_ready = pyqtSignal()
    play_pause_requested = pyqtSignal()

    def __init__(self, player: mpv.MPV, depth_worker: DepthWorker, depth_w: int = 252, depth_h: int = 140) -> None:
        super().__init__()
        self.mpv = player
        self._depth_worker = depth_worker
        self._depth_w = max(140, (depth_w // 14) * 14)
        self._depth_h = max(84, (depth_h // 14) * 14)

        self._mpv_ctx: mpv.MpvRenderContext | None = None
        self._get_proc_addr_cb = None
        self._gl_initialized = False
        self._shader: QOpenGLShaderProgram | None = None
        self._vao: QOpenGLVertexArrayObject | None = None
        self._video_fbo: QOpenGLFramebufferObject | None = None
        self._capture_fbo: QOpenGLFramebufferObject | None = None
        self._depth_tex: int = 0
        self._depth_tex_size: tuple[int, int] = (0, 0)
        self._pending_depth_upload: tuple[bytes, int, int] | None = None
        self._video_dirty = True

        self.mode: int = 0  # 0=3D SBS, 1=Depth Map, 2=2D
        self.strength: float = 0.022
        self.convergence: float = 0.45

        self.overlay = HudOverlay(self)
        self.overlay.setGeometry(self.rect())
        self.overlay.raise_()

        self._mpv_frame_ready.connect(self._on_mpv_frame, Qt.ConnectionType.QueuedConnection)
        self._depth_worker.depth_ready.connect(self._on_depth_ready)

    def initializeGL(self) -> None:
        self._shader = QOpenGLShaderProgram(self)
        self._shader.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, VERT_SHADER_SRC)
        self._shader.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, FRAG_SHADER_SRC)
        self._shader.link()

        self._vao = QOpenGLVertexArrayObject(self)
        self._vao.create()

        self._depth_tex = int(gl.glGenTextures(1))
        gl.glBindTexture(gl.GL_TEXTURE_2D, self._depth_tex)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_EDGE)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE)
        gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1)
        gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_R8, 1, 1, 0, gl.GL_RED, gl.GL_UNSIGNED_BYTE, bytes([128]))
        self._depth_tex_size = (1, 1)

        def _get_proc_addr(_ctx, name: bytes) -> int:
            gl_ctx = QOpenGLContext.currentContext()
            if gl_ctx is None:
                return 0
            ptr = gl_ctx.getProcAddress(QByteArray(name))
            return int(ptr) if ptr else 0

        self._get_proc_addr_cb = mpv.MpvGlGetProcAddressFn(_get_proc_addr)
        self._mpv_ctx = mpv.MpvRenderContext(
            self.mpv,
            "opengl",
            opengl_init_params={"get_proc_address": self._get_proc_addr_cb},
        )
        self._mpv_ctx.update_cb = lambda: self._mpv_frame_ready.emit()

        self._gl_initialized = True
        self.gl_ready.emit()

    def _on_mpv_frame(self) -> None:
        if self._mpv_ctx is not None:
            try:
                self._mpv_ctx.update()
            except Exception:
                pass
            self._video_dirty = True
            self.update()

    def _on_depth_ready(self, data: bytes, w: int, h: int, _fps: float) -> None:
        self._pending_depth_upload = (data, w, h)
        self.update()

    def set_depth_size(self, depth_w: int, depth_h: int) -> None:
        nw = max(140, (int(depth_w) // 14) * 14)
        nh = max(84, (int(depth_h) // 14) * 14)
        if nw != self._depth_w or nh != self._depth_h:
            self._depth_w = nw
            self._depth_h = nh
            self._capture_fbo = None
            self._video_dirty = True
            self.update()

    def _ensure_fbos(self, vw: int, vh: int) -> None:
        if self._video_fbo is None or self._video_fbo.width() != vw or self._video_fbo.height() != vh:
            fmt = QOpenGLFramebufferObjectFormat()
            fmt.setInternalTextureFormat(gl.GL_RGBA8)
            self._video_fbo = QOpenGLFramebufferObject(QSize(vw, vh), fmt)
            self._video_dirty = True
        if self._capture_fbo is None:
            fmt = QOpenGLFramebufferObjectFormat()
            fmt.setInternalTextureFormat(gl.GL_RGBA8)
            self._capture_fbo = QOpenGLFramebufferObject(QSize(self._depth_w, self._depth_h), fmt)

    def paintGL(self) -> None:
        if not self._gl_initialized or self._mpv_ctx is None or self._shader is None or self._vao is None:
            return

        dpr = self.devicePixelRatioF()
        full_w = max(2, int(round(self.width() * dpr)))
        full_h = max(2, int(round(self.height() * dpr)))
        vid_w = max(2, full_w // 2) if self.mode == 0 else full_w
        vid_h = full_h
        self._ensure_fbos(vid_w, vid_h)

        if self._video_dirty and self._video_fbo is not None:
            self._video_dirty = False
            try:
                self._mpv_ctx.render(
                    flip_y=True,
                    block_for_target_time=False,
                    opengl_fbo={"w": vid_w, "h": vid_h, "fbo": int(self._video_fbo.handle())},
                )
            except Exception:
                pass

            if self._depth_worker.is_idle() and self._capture_fbo is not None:
                gl.glBindFramebuffer(gl.GL_READ_FRAMEBUFFER, int(self._video_fbo.handle()))
                gl.glBindFramebuffer(gl.GL_DRAW_FRAMEBUFFER, int(self._capture_fbo.handle()))
                gl.glBlitFramebuffer(
                    0, 0, vid_w, vid_h,
                    0, 0, self._depth_w, self._depth_h,
                    gl.GL_COLOR_BUFFER_BIT, gl.GL_LINEAR,
                )
                gl.glBindFramebuffer(gl.GL_READ_FRAMEBUFFER, int(self._capture_fbo.handle()))
                gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, 1)
                raw = gl.glReadPixels(0, 0, self._depth_w, self._depth_h, gl.GL_RGB, gl.GL_UNSIGNED_BYTE)
                if raw:
                    self._depth_worker.submit_frame(bytes(raw), self._depth_w, self._depth_h)

        if self._pending_depth_upload is not None:
            data, dw, dh = self._pending_depth_upload
            self._pending_depth_upload = None
            gl.glBindTexture(gl.GL_TEXTURE_2D, self._depth_tex)
            gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1)
            if self._depth_tex_size != (dw, dh):
                gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_R8, dw, dh, 0, gl.GL_RED, gl.GL_UNSIGNED_BYTE, data)
                self._depth_tex_size = (dw, dh)
            else:
                gl.glTexSubImage2D(gl.GL_TEXTURE_2D, 0, 0, 0, dw, dh, gl.GL_RED, gl.GL_UNSIGNED_BYTE, data)

        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, int(self.defaultFramebufferObject()))
        gl.glDisable(gl.GL_DEPTH_TEST)
        gl.glDisable(gl.GL_BLEND)
        gl.glDisable(gl.GL_SCISSOR_TEST)
        gl.glViewport(0, 0, full_w, full_h)
        gl.glClearColor(0.03, 0.04, 0.06, 1.0)
        gl.glClear(gl.GL_COLOR_BUFFER_BIT)

        if self._video_fbo is None:
            return

        self._shader.bind()
        self._shader.setUniformValue("u_video", 0)
        self._shader.setUniformValue("u_depth", 1)
        self._shader.setUniformValue("u_mode", int(self.mode))
        self._shader.setUniformValue("u_strength", float(self.strength))
        self._shader.setUniformValue("u_convergence", float(self.convergence))

        gl.glActiveTexture(gl.GL_TEXTURE0)
        gl.glBindTexture(gl.GL_TEXTURE_2D, int(self._video_fbo.texture()))
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_EDGE)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE)

        gl.glActiveTexture(gl.GL_TEXTURE1)
        gl.glBindTexture(gl.GL_TEXTURE_2D, self._depth_tex)

        self._vao.bind()
        if self.mode == 0:
            half_w = full_w // 2
            gl.glViewport(0, 0, half_w, full_h)
            self._shader.setUniformValue("u_eye", -1.0)
            gl.glDrawArrays(gl.GL_TRIANGLE_STRIP, 0, 4)
            gl.glViewport(half_w, 0, full_w - half_w, full_h)
            self._shader.setUniformValue("u_eye", 1.0)
            gl.glDrawArrays(gl.GL_TRIANGLE_STRIP, 0, 4)
        else:
            gl.glViewport(0, 0, full_w, full_h)
            self._shader.setUniformValue("u_eye", 0.0)
            gl.glDrawArrays(gl.GL_TRIANGLE_STRIP, 0, 4)
        self._vao.release()
        self._shader.release()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.play_pause_requested.emit()
            event.accept()
            return
        super().mousePressEvent(event)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self.overlay.setGeometry(self.rect())

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self.overlay.setGeometry(self.rect())
        self.overlay.raise_()

    def shutdown_gl(self) -> None:
        if not self._gl_initialized:
            return
        self.makeCurrent()
        try:
            if self._mpv_ctx is not None:
                self._mpv_ctx.update_cb = None
                self._mpv_ctx.free()
                self._mpv_ctx = None
            if self._depth_tex:
                gl.glDeleteTextures([self._depth_tex])
                self._depth_tex = 0
            self._video_fbo = None
            self._capture_fbo = None
            self._vao = None
            self._shader = None
        finally:
            self._gl_initialized = False
            self.doneCurrent()


class Live3DWindow(QMainWindow):
    def __init__(
        self,
        initial_file: Path | None,
        model_path: Path,
        depth_w: int,
        depth_h: int,
        device_pref: str = "auto",
        hwdec: str = "auto-copy",
        target_fps: float = 15.0,
        auto_calibrate: bool = False,
    ) -> None:
        super().__init__()
        self.setWindowTitle("SRT MPV Live 3D — Depth-Anything-V2 + GLSL Stereo")
        self.setAcceptDrops(True)
        self.resize(1440, 620)
        self.setStyleSheet(
            "QMainWindow { background-color: #0b0e14; color: #e2e8f0; }"
            "QWidget { color: #e2e8f0; }"
            "QPushButton { background: #181d27; border: 1px solid #2b3344; border-radius: 4px; padding: 4px 9px; font-size: 12px; }"
            "QPushButton:hover { background: #232a38; }"
            "QPushButton:checked { background: #1d4ed8; border-color: #38bdf8; color: #ffffff; }"
            "QLabel { color: #cbd5e1; font-size: 11px; }"
        )

        self._closing = False
        self._pending_file = initial_file
        self._current_file: Path | None = None
        self._model_path = model_path
        self._device_pref = device_pref
        self._target_fps = target_fps
        self._depth_w = depth_w
        self._depth_h = depth_h
        self._provider_label = "..."
        self._depth_fps = 0.0
        self._dragging_slider = False
        self._export_worker: ExportWorker | None = None
        self._calib_worker: CalibrateWorker | None = None

        self.mpv = mpv.MPV(
            vo="libmpv",
            hwdec=hwdec,
            keep_open="yes",
            idle="yes",
            osc=False,
            osd_level=0,
            input_default_bindings=False,
            input_vo_keyboard=False,
        )

        self.depth_worker = DepthWorker(model_path, device_pref=device_pref)
        self.depth_worker.depth_ready.connect(self._on_depth_fps)
        self.depth_worker.provider_ready.connect(self._on_provider_ready)
        self.depth_worker.status_msg.connect(self._show_hud)
        self.depth_worker.start()

        self._build_ui(depth_w, depth_h)
        self._bind_shortcuts()

        self._hud_timer = QTimer(self)
        self._hud_timer.setSingleShot(True)
        self._hud_timer.setInterval(2200)
        self._hud_timer.timeout.connect(self._clear_hud)

        self._tick_timer = QTimer(self)
        self._tick_timer.setInterval(120)
        self._tick_timer.timeout.connect(self._tick_ui)
        self._tick_timer.start()

        if auto_calibrate:
            QTimer.singleShot(250, self._on_calibrate_clicked)

    def _build_ui(self, depth_w: int, depth_h: int) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(4)

        self.gl_view = Live3DGLView(self.mpv, self.depth_worker, depth_w=depth_w, depth_h=depth_h)
        self.gl_view.gl_ready.connect(self._on_gl_ready)
        self.gl_view.play_pause_requested.connect(self.toggle_play)
        root.addWidget(self.gl_view, stretch=1)

        self._controls = QWidget(self)
        cv = QVBoxLayout(self._controls)
        cv.setContentsMargins(0, 0, 0, 0)
        cv.setSpacing(4)

        self.export_bar = QProgressBar()
        self.export_bar.setFixedHeight(14)
        self.export_bar.setVisible(False)
        self.export_bar.setStyleSheet(
            "QProgressBar { background: #181d27; border: 1px solid #2b3344; border-radius: 3px; text-align: center; font-size: 10px; color: #f8fafc; }"
            "QProgressBar::chunk { background: #2563eb; }"
        )
        cv.addWidget(self.export_bar)

        self.seek_slider = QSlider(Qt.Orientation.Horizontal)
        self.seek_slider.setRange(0, 0)
        self.seek_slider.sliderPressed.connect(lambda: setattr(self, "_dragging_slider", True))
        self.seek_slider.sliderReleased.connect(self._on_slider_released)
        cv.addWidget(self.seek_slider)

        bar = QHBoxLayout()
        bar.setSpacing(6)

        self.btn_play = QPushButton("Play / Pause")
        self.btn_play.clicked.connect(self.toggle_play)
        bar.addWidget(self.btn_play)

        self.time_label = QLabel("00:00 / 00:00")
        bar.addWidget(self.time_label)

        self.fps_label = QLabel("Depth: -- fps")
        self.fps_label.setStyleSheet("color: #7dd3fc; font-weight: 600;")
        bar.addWidget(self.fps_label)

        bar.addStretch(1)

        self.mode_group = QButtonGroup(self)
        self.btn_sbs = QPushButton("3D SBS (1)")
        self.btn_depth = QPushButton("Depth Map (2)")
        self.btn_2d = QPushButton("2D (3)")
        for btn, idx in ((self.btn_sbs, 0), (self.btn_depth, 1), (self.btn_2d, 2)):
            btn.setCheckable(True)
            btn.clicked.connect(lambda _c, m=idx: self.set_mode(m))
            self.mode_group.addButton(btn)
            bar.addWidget(btn)
        self.btn_sbs.setChecked(True)

        bar.addWidget(QLabel("3D Strength:"))
        self.strength_slider = QSlider(Qt.Orientation.Horizontal)
        self.strength_slider.setRange(0, 50)
        self.strength_slider.setValue(22)
        self.strength_slider.setFixedWidth(100)
        self.strength_slider.valueChanged.connect(self._on_strength_changed)
        bar.addWidget(self.strength_slider)

        bar.addWidget(QLabel("Convergence:"))
        self.conv_slider = QSlider(Qt.Orientation.Horizontal)
        self.conv_slider.setRange(0, 100)
        self.conv_slider.setValue(45)
        self.conv_slider.setFixedWidth(90)
        self.conv_slider.valueChanged.connect(self._on_conv_changed)
        bar.addWidget(self.conv_slider)

        self.btn_calibrate = QPushButton("Calibrate")
        self.btn_calibrate.setToolTip("Run quick depth-resolution stress test for this GPU/CPU")
        self.btn_calibrate.clicked.connect(self._on_calibrate_clicked)
        bar.addWidget(self.btn_calibrate)

        self.btn_export = QPushButton("Export 3D...")
        self.btn_export.setToolTip("Render full 3D Full-SBS MP4 (HEVC preferred, H.264 fallback)")
        self.btn_export.clicked.connect(self._on_export_clicked)
        bar.addWidget(self.btn_export)

        self.btn_open = QPushButton("Open...")
        self.btn_open.clicked.connect(self._open_dialog)
        bar.addWidget(self.btn_open)

        cv.addLayout(bar)
        root.addWidget(self._controls)

    def _bind_shortcuts(self) -> None:
        QShortcut(QKeySequence("Space"), self, self.toggle_play)
        QShortcut(QKeySequence("1"), self, lambda: self.set_mode(0))
        QShortcut(QKeySequence("2"), self, lambda: self.set_mode(1))
        QShortcut(QKeySequence("3"), self, lambda: self.set_mode(2))
        QShortcut(QKeySequence("D"), self, lambda: self.set_mode(1 if self.gl_view.mode != 1 else 0))
        QShortcut(QKeySequence("Left"), self, lambda: self.seek_rel(-5.0))
        QShortcut(QKeySequence("Right"), self, lambda: self.seek_rel(5.0))
        QShortcut(QKeySequence("["), self, lambda: self.strength_slider.setValue(max(0, self.strength_slider.value() - 3)))
        QShortcut(QKeySequence("]"), self, lambda: self.strength_slider.setValue(min(50, self.strength_slider.value() + 3)))
        QShortcut(QKeySequence("-"), self, lambda: self.conv_slider.setValue(max(0, self.conv_slider.value() - 5)))
        QShortcut(QKeySequence("="), self, lambda: self.conv_slider.setValue(min(100, self.conv_slider.value() + 5)))
        QShortcut(QKeySequence("F"), self, self.toggle_fullscreen)
        QShortcut(QKeySequence("Escape"), self, self._on_escape)

    def _show_hud(self, text: str) -> None:
        self.gl_view.overlay.hud_text = text
        self.gl_view.overlay.sbs_mode = (self.gl_view.mode == 0)
        self.gl_view.overlay.update()
        self._hud_timer.start()

    def _clear_hud(self) -> None:
        self.gl_view.overlay.hud_text = ""
        self.gl_view.overlay.update()

    def _on_gl_ready(self) -> None:
        if self._pending_file is not None and self._pending_file.is_file():
            self.load_video(self._pending_file)
            self._pending_file = None

    def load_video(self, path: Path) -> None:
        self._current_file = path.resolve()
        self.mpv.play(str(self._current_file))
        self.setWindowTitle(f"{path.name} — SRT MPV Live 3D")
        self._show_hud(f"Live 3D SBS: {path.name}")

    def _on_provider_ready(self, label: str) -> None:
        self._provider_label = label
        self.fps_label.setText(f"Depth ({label}): -- fps")

    def _on_depth_fps(self, _data: bytes, _w: int, _h: int, fps: float) -> None:
        self._depth_fps = fps
        self.fps_label.setText(f"Depth ({self._provider_label}): {fps:.1f} fps")

    def _on_strength_changed(self, val: int) -> None:
        self.gl_view.strength = val / 1000.0
        self.gl_view.update()
        self._show_hud(f"3D Strength: {val * 4}%")

    def _on_conv_changed(self, val: int) -> None:
        self.gl_view.convergence = val / 100.0
        self.gl_view.update()
        self._show_hud(f"Convergence: {val}%")

    def set_mode(self, mode: int) -> None:
        self.gl_view.mode = mode
        self.gl_view._video_dirty = True
        self.btn_sbs.setChecked(mode == 0)
        self.btn_depth.setChecked(mode == 1)
        self.btn_2d.setChecked(mode == 2)
        self.gl_view.update()
        self._show_hud({0: "Mode: Live 3D Full-SBS", 1: "Mode: Live Depth Map", 2: "Mode: 2D Original"}[mode])

    def _on_calibrate_clicked(self) -> None:
        if self._calib_worker is not None and self._calib_worker.isRunning():
            return
        self.depth_worker.set_paused(True)
        self.btn_calibrate.setEnabled(False)
        self.btn_calibrate.setText("Testing...")
        worker = CalibrateWorker(self._model_path, device_pref=self._device_pref, target_fps=self._target_fps)
        worker.status.connect(self._show_hud)
        worker.done.connect(self._on_calibrate_done)
        worker.failed.connect(self._on_calibrate_failed)
        self._calib_worker = worker
        worker.start()

    def _on_calibrate_done(self, res: dict) -> None:
        self.depth_worker.set_paused(False)
        self.btn_calibrate.setEnabled(True)
        self.btn_calibrate.setText("Calibrate")
        rw, rh = res.get("recommended", [self._depth_w, self._depth_h])
        rfps = float(res.get("recommended_fps", 0.0))
        prov = str(res.get("provider", self._provider_label))
        self._depth_w, self._depth_h = int(rw), int(rh)
        self.gl_view.set_depth_size(self._depth_w, self._depth_h)
        self._show_hud(f"Calibrated ({prov}): {self._depth_w}x{self._depth_h} @ {rfps:.1f} fps")

    def _on_calibrate_failed(self, msg: str) -> None:
        self.depth_worker.set_paused(False)
        self.btn_calibrate.setEnabled(True)
        self.btn_calibrate.setText("Calibrate")
        self._show_hud(msg)

    def _on_export_clicked(self) -> None:
        if self._export_worker is not None and self._export_worker.isRunning():
            self._export_worker.cancel()
            self.btn_export.setEnabled(False)
            self.btn_export.setText("Cancelling...")
            return
        if self._current_file is None or not self._current_file.is_file():
            self._show_hud("Open a video first before exporting")
            return

        default_out = self._current_file.with_name(f"{self._current_file.stem}_3d_sbs.mp4")
        out_str, _ = QFileDialog.getSaveFileName(
            self,
            "Export Full-SBS 3D Video",
            str(default_out),
            "MP4 Video (*.mp4);;All Files (*)",
        )
        if not out_str:
            return
        out_path = Path(out_str)
        if out_path.resolve() == self._current_file.resolve():
            self._show_hud("Output file cannot overwrite source video")
            return

        w, h, fps, dur = 0, 0, 30.0, 0.0
        try:
            vp = self.mpv.video_params or {}
            w = int(vp.get("dw") or vp.get("w") or 0)
            h = int(vp.get("dh") or vp.get("h") or 0)
            fps = float(self.mpv.estimated_vf_fps or self.mpv.container_fps or 30.0)
            dur = float(self.mpv.duration or 0.0)
        except Exception:
            pass

        worker = ExportWorker(
            src_path=self._current_file,
            out_path=out_path,
            model_path=self._model_path,
            device_pref=self._device_pref,
            depth_w=self._depth_w,
            depth_h=self._depth_h,
            strength=self.gl_view.strength,
            convergence=self.gl_view.convergence,
            fallback_w=w,
            fallback_h=h,
            fallback_fps=fps,
            fallback_dur=dur,
        )
        worker.progress.connect(self._on_export_progress)
        worker.finished_ok.connect(self._on_export_done)
        worker.failed.connect(self._on_export_failed)
        self._export_worker = worker
        self.export_bar.setRange(0, 0)
        self.export_bar.setFormat("Starting 3D export...")
        self.export_bar.setVisible(True)
        self.btn_export.setText("Cancel Export")
        worker.start()

    def _on_export_progress(self, done: int, total: int, fps: float, enc: str) -> None:
        if total > 0:
            self.export_bar.setRange(0, total)
            self.export_bar.setValue(min(done, total))
            pct = int(round((done / total) * 100))
            self.export_bar.setFormat(f"Exporting 3D ({enc}): {done}/{total} frames ({pct}%) · {fps:.1f} fps")
        else:
            self.export_bar.setRange(0, 0)
            self.export_bar.setFormat(f"Exporting 3D ({enc}): {done} frames · {fps:.1f} fps")

    def _on_export_done(self, out_path: str, enc: str) -> None:
        self.export_bar.setVisible(False)
        self.btn_export.setEnabled(True)
        self.btn_export.setText("Export 3D...")
        self._show_hud(f"Exported 3D ({enc}): {Path(out_path).name}")

    def _on_export_failed(self, msg: str) -> None:
        self.export_bar.setVisible(False)
        self.btn_export.setEnabled(True)
        self.btn_export.setText("Export 3D...")
        self._show_hud(msg)

    def toggle_play(self) -> None:
        try:
            self.mpv.pause = not bool(self.mpv.pause)
        except Exception:
            pass

    def seek_rel(self, sec: float) -> None:
        try:
            self.mpv.command("seek", sec, "relative")
        except Exception:
            pass

    def _on_slider_released(self) -> None:
        self._dragging_slider = False
        try:
            self.mpv.command("seek", self.seek_slider.value() / 1000.0, "absolute")
        except Exception:
            pass

    def toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
            self._controls.setVisible(True)
        else:
            self._controls.setVisible(False)
            self.showFullScreen()

    def _on_escape(self) -> None:
        if self.isFullScreen():
            self.toggle_fullscreen()
        else:
            self.close()

    def _tick_ui(self) -> None:
        if self._closing:
            return
        try:
            dur = self.mpv.duration or 0.0
            pos = self.mpv.time_pos or 0.0
        except Exception:
            return
        if dur > 0:
            max_ms = int(round(dur * 1000.0))
            if self.seek_slider.maximum() != max_ms:
                self.seek_slider.setRange(0, max_ms)
            if not self._dragging_slider:
                self.seek_slider.setValue(min(max_ms, max(0, int(round(pos * 1000.0)))))
            self.time_label.setText(f"{fmt_time(pos)} / {fmt_time(dur)}")

    def _open_dialog(self) -> None:
        path_str, _ = QFileDialog.getOpenFileName(
            self, "Open Video", str(Path.home()), "Videos (*.mp4 *.mkv *.webm *.mov *.avi *.m4v);;All Files (*)"
        )
        if path_str:
            self.load_video(Path(path_str))

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event: QDragMoveEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        for url in event.mimeData().urls():
            if url.isLocalFile():
                p = Path(url.toLocalFile())
                if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
                    event.acceptProposedAction()
                    self.load_video(p)
                    return
        event.ignore()

    def closeEvent(self, event: QCloseEvent) -> None:
        self._closing = True
        self._tick_timer.stop()
        self._hud_timer.stop()
        if self._export_worker is not None and self._export_worker.isRunning():
            self._export_worker.cancel()
            self._export_worker.wait(2000)
        if self._calib_worker is not None and self._calib_worker.isRunning():
            self._calib_worker.wait(2000)
        self.depth_worker.stop_worker()
        self.depth_worker.wait(1000)
        self.gl_view.shutdown_gl()
        try:
            self.mpv.terminate()
        except Exception:
            pass
        super().closeEvent(event)


def main() -> None:
    parser = argparse.ArgumentParser(description="Live 2D-to-3D Full-SBS player & exporter (Depth-Anything-V2 + GLSL).")
    parser.add_argument("file", nargs="?", type=Path, default=None, help="Video file to play")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Path to Depth-Anything-V2 ONNX model")
    parser.add_argument("--depth-width", type=int, default=None, help="Depth inference width (multiple of 14)")
    parser.add_argument("--depth-height", type=int, default=None, help="Depth inference height (multiple of 14)")
    parser.add_argument("--calibrate", action="store_true", help="Run fresh depth-resolution stress test and save result")
    parser.add_argument("--no-auto-calibrate", action="store_true", help="Skip automatic first-run calibration when no cache exists")
    parser.add_argument("--target-fps", type=float, default=15.0, help="Target depth FPS for auto-calibration (default: 15)")
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cuda", "dml", "rocm", "openvino", "cpu"),
        help="ONNX Runtime execution provider preference (default: auto)",
    )
    parser.add_argument("--hwdec", default="auto-copy", help="libmpv hwdec mode (default: auto-copy)")
    args = parser.parse_args()

    depth_w, depth_h = args.depth_width, args.depth_height
    auto_calibrate = False
    if args.calibrate:
        res = benchmark_depth_resolutions(
            args.model,
            device_pref=args.device,
            target_fps=args.target_fps,
            progress_cb=lambda msg: print(msg, flush=True),
        )
        print(json.dumps(res, indent=2), flush=True)
        if depth_w is None or depth_h is None:
            depth_w, depth_h = int(res["recommended"][0]), int(res["recommended"][1])
        if args.file is None:
            sys.exit(0)
    elif depth_w is None or depth_h is None:
        cached = load_cached_benchmark(args.model, args.device)
        if cached is not None:
            depth_w, depth_h = int(cached["recommended"][0]), int(cached["recommended"][1])
        else:
            depth_w, depth_h = 252, 140
            auto_calibrate = not args.no_auto_calibrate

    gl_fmt = QSurfaceFormat()
    gl_fmt.setVersion(3, 3)
    gl_fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    QSurfaceFormat.setDefaultFormat(gl_fmt)

    app = QApplication(sys.argv)
    app.setDesktopFileName("srt-mpv-player")
    try:
        locale.setlocale(locale.LC_NUMERIC, "C")
    except locale.Error:
        pass

    win = Live3DWindow(
        args.file,
        args.model,
        depth_w,
        depth_h,
        device_pref=args.device,
        hwdec=args.hwdec,
        target_fps=args.target_fps,
        auto_calibrate=auto_calibrate,
    )
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
