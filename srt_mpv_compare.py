#!/usr/bin/env python3
"""
srt-mpv-compare — Synchronized multi-video comparison tool (companion to srt-mpv-player).

Architecture:
- N libmpv instances (default 2: A & B) rendered into per-stream QOpenGLFramebufferObjects
  with block_for_target_time=False.
- Single QOpenGLWidget composites cached FBO textures into defaultFramebufferObject()
  using a GLSL 330 core shader + physical-pixel glScissor for 60+ fps wipe dragging,
  side-by-side comparison, in-place A/B flip, and synced zoom/pan.
- Separate transparent CompareOverlay child widget renders the divider handle,
  filename/resolution/timestamp badges, and HUD notifications without touching the GL FBO.
"""
import argparse
import ctypes
import locale
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

if os.environ.get("WAYLAND_DISPLAY") and not os.environ.get("QT_QPA_PLATFORM"):
    os.environ["QT_QPA_PLATFORM"] = "wayland"

if sys.platform == "win32":
    _base = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
    os.environ["PATH"] = os.pathsep.join([str(_base), str(_base.parent), os.environ.get("PATH", "")])

from OpenGL import GL as gl
from PyQt6.QtCore import QByteArray, QEvent, QObject, QPoint, QPointF, QRect, QRectF, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import (
    QCloseEvent,
    QColor,
    QDragEnterEvent,
    QDragMoveEvent,
    QDropEvent,
    QFont,
    QFontMetrics,
    QKeyEvent,
    QKeySequence,
    QMouseEvent,
    QOpenGLContext,
    QPainter,
    QPaintEvent,
    QPen,
    QRegion,
    QResizeEvent,
    QShortcut,
    QShowEvent,
    QSurfaceFormat,
    QWheelEvent,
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
    QPushButton,
    QSizePolicy,
    QSlider,
    QStyle,
    QVBoxLayout,
    QWidget,
)

try:
    import mpv
except (ImportError, OSError) as exc:
    hint = (
        "Ensure libmpv-2.dll (or mpv-2.dll) is next to srt_mpv_compare.py or on PATH, and pip install python-mpv."
        if sys.platform == "win32"
        else "Install libmpv and python-mpv."
    )
    sys.stderr.write(f"Failed to load python-mpv / libmpv ({exc}). {hint}\n")
    sys.exit(1)

VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v", ".ts", ".flv", ".wmv", ".mpg", ".mpeg"}
PLAYBACK_RATES = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)

VERT_SHADER_SRC = """#version 330 core
out vec2 v_uv;
uniform vec2 u_pan;
uniform float u_zoom;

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
    // Apply synced zoom & pan around viewport center in normalized UV space
    v_uv = (uv[gl_VertexID] - vec2(0.5)) / u_zoom + vec2(0.5) - u_pan;
}
"""

FRAG_SHADER_SRC = """#version 330 core
in vec2 v_uv;
out vec4 frag_color;
uniform sampler2D u_tex;
uniform vec2 u_uv_offset;
uniform vec2 u_uv_scale;

void main() {
    if (v_uv.x < 0.0 || v_uv.x > 1.0 || v_uv.y < 0.0 || v_uv.y > 1.0) {
        frag_color = vec4(0.04, 0.05, 0.07, 1.0);
        return;
    }
    frag_color = texture(u_tex, u_uv_offset + v_uv * u_uv_scale);
}
"""


def fmt_time_ms(sec: float | None) -> str:
    if sec is None or sec < 0:
        return "--:--.---"
    total_ms = int(round(sec * 1000.0))
    ms = total_ms % 1000
    s = (total_ms // 1000) % 60
    m = (total_ms // 60000) % 60
    h = total_ms // 3600000
    if h > 0:
        return f"{h:d}:{m:02d}:{s:02d}.{ms:03d}"
    return f"{m:02d}:{s:02d}.{ms:03d}"


@dataclass
class StreamSlot:
    label: str
    path: Path
    player: mpv.MPV
    ctx: mpv.MpvRenderContext | None = None
    fbo: QOpenGLFramebufferObject | None = None
    dirty: bool = True
    duration: float = 0.0
    time_pos: float = 0.0
    fps: float = 0.0
    width: int = 0
    height: int = 0
    display_ar: float = 0.0
    offset_sec: float = 0.0


class ClickSeekSlider(QSlider):
    seek_clicked = pyqtSignal(int)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.maximum() > self.minimum():
            ratio = max(0.0, min(1.0, event.position().x() / max(1.0, float(self.width()))))
            val = int(round(self.minimum() + ratio * (self.maximum() - self.minimum())))
            self.setValue(val)
            self.seek_clicked.emit(val)
            event.accept()
            return
        super().mousePressEvent(event)


class SbsMirrorWidget(QWidget):
    """Zero-parallax right-eye mirror of a left-eye UI bar for 3D SBS displays."""

    def __init__(self, source: QWidget, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._source = source
        self._sbs_enabled = False
        self._painting = False
        self._grab_child: QWidget | None = None
        self.setMouseTracking(True)
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setVisible(False)
        self._source.installEventFilter(self)

    def set_sbs_enabled(self, enabled: bool) -> None:
        self._sbs_enabled = bool(enabled)
        self.setVisible(self._sbs_enabled and not self._source.isHidden())
        if self.isVisible():
            self._sync_height_and_update()

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if obj is self._source:
            et = event.type()
            if et == QEvent.Type.Show:
                if self._sbs_enabled:
                    self.setVisible(True)
                    QTimer.singleShot(0, self._sync_height_and_update)
            elif et == QEvent.Type.Hide:
                self.setVisible(False)
            elif et in (QEvent.Type.Paint, QEvent.Type.Resize, QEvent.Type.LayoutRequest):
                if self._sbs_enabled and self.isVisible() and not self._painting:
                    QTimer.singleShot(0, self._sync_height_and_update)
        return super().eventFilter(obj, event)

    def _sync_height_and_update(self) -> None:
        if not self._sbs_enabled or self._source.isHidden():
            return
        h = self._source.height() or self._source.sizeHint().height()
        if h > 0 and self.height() != h:
            self.setFixedHeight(h)
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        if self._painting or not self._sbs_enabled or self._source.isHidden():
            return
        self._painting = True
        try:
            painter = QPainter(self)
            self._source.render(painter, QPoint(0, 0), QRegion(), QWidget.RenderFlag.DrawChildren)
            painter.end()
        finally:
            self._painting = False

    def _forward_mouse(self, event: QMouseEvent) -> None:
        pt = event.position().toPoint()
        if event.type() == QEvent.Type.MouseButtonPress:
            target = self._source.childAt(pt) or self._source
            self._grab_child = target
        else:
            target = self._grab_child or self._source.childAt(pt) or self._source
        if event.type() == QEvent.Type.MouseButtonRelease:
            self._grab_child = None
        local_pt = target.mapFrom(self._source, pt)
        mapped = QMouseEvent(
            event.type(),
            QPointF(local_pt),
            event.globalPosition(),
            event.button(),
            event.buttons(),
            event.modifiers(),
        )
        QApplication.sendEvent(target, mapped)
        QTimer.singleShot(0, self.update)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self._forward_mouse(event)
        event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        self._forward_mouse(event)
        event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._forward_mouse(event)
        event.accept()


class CompareOverlay(QWidget):
    """Transparent overlay for wipe divider, labels, timestamps, and HUD."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.mode: str = "wipe"  # "wipe" | "sbs" | "flip" | "sbs_wipe" | "binocular"
        self.split_ratio: float = 0.5
        self.flip_index: int = 0
        self.labels: list[str] = []
        self.hud_text: str = ""
        self.zoom: float = 1.0
        self.offset_ms: int = 0
        self.content_rect: QRect = QRect()

    def _draw_wipe_handle(self, painter: QPainter, x: int, h: int) -> None:
        pen = QPen(QColor(56, 189, 248, 220), 2)
        painter.setPen(pen)
        painter.drawLine(x, 0, x, h)

        pill_w, pill_h = 26, 44
        pill_rect = QRect(x - pill_w // 2, h // 2 - pill_h // 2, pill_w, pill_h)
        painter.setBrush(QColor(15, 23, 36, 215))
        painter.setPen(QPen(QColor(56, 189, 248, 230), 1.5))
        painter.drawRoundedRect(pill_rect, 10, 10)

        painter.setPen(QPen(QColor(226, 232, 240, 230), 1.5))
        cy = h // 2
        painter.drawLine(x - 5, cy, x - 9, cy)
        painter.drawLine(x + 5, cy, x + 9, cy)
        painter.drawLine(x - 7, cy - 3, x - 9, cy)
        painter.drawLine(x - 7, cy + 3, x - 9, cy)
        painter.drawLine(x + 7, cy - 3, x + 9, cy)
        painter.drawLine(x + 7, cy + 3, x + 9, cy)

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w = self.width()
        h = self.height()
        cr = self.content_rect if (self.content_rect.isValid() and self.content_rect.width() > 0) else QRect(0, 0, w, h)
        cx0, cy0, cw, ch = cr.x(), cr.y(), cr.width(), cr.height()
        half_w = cw // 2

        # Divider line + handle in wipe / 3D dual-eye wipe modes
        if self.mode == "wipe":
            self._draw_wipe_handle(painter, cx0 + int(round(self.split_ratio * cw)), h)
        elif self.mode == "sbs_wipe":
            eye_x = int(round(self.split_ratio * half_w))
            self._draw_wipe_handle(painter, cx0 + eye_x, h)
            self._draw_wipe_handle(painter, cx0 + half_w + eye_x, h)
        elif self.mode == "sbs":
            painter.setPen(QPen(QColor(148, 163, 184, 110), 1))
            painter.drawLine(w // 2, 0, w // 2, h)
        # Note: "binocular" intentionally draws NO center line or asymmetrical corner badges.

        # Corner badges
        font = QFont("monospace", 9)
        font.setStyleHint(QFont.StyleHint.Monospace)
        painter.setFont(font)
        fm = QFontMetrics(font)

        def draw_badge(text: str, x_pos: int, y_pos: int, align_right: bool = False, accent: bool = False) -> None:
            if not text:
                return
            pad_x, pad_y = 8, 4
            tw = fm.horizontalAdvance(text)
            th = fm.height()
            bw = tw + pad_x * 2
            bh = th + pad_y * 2
            bx = x_pos - bw if align_right else x_pos
            rect = QRect(bx, y_pos, bw, bh)
            painter.setBrush(QColor(10, 14, 22, 195))
            border = QColor(56, 189, 248, 200) if accent else QColor(148, 163, 184, 95)
            painter.setPen(QPen(border, 1))
            painter.drawRoundedRect(rect, 5, 5)
            painter.setPen(QColor(241, 245, 249))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)

        if self.mode == "flip":
            idx = min(self.flip_index, max(0, len(self.labels) - 1))
            if self.labels:
                draw_badge(f"[ACTIVE] {self.labels[idx]}", 10, 10, align_right=False, accent=True)
        elif self.mode == "sbs_wipe":
            # Mirror compact labels into both eyes aligned to the active stereo rect
            for ox in (cx0, cx0 + half_w):
                if len(self.labels) >= 1:
                    draw_badge("A", ox + 10, cy0 + 10, align_right=False)
                if len(self.labels) >= 2:
                    draw_badge("B", ox + half_w - 10, cy0 + 10, align_right=True)
        elif self.mode != "binocular":
            if len(self.labels) >= 1:
                draw_badge(self.labels[0], 10, 10, align_right=False)
            if len(self.labels) >= 2:
                draw_badge(self.labels[1], w - 10, 10, align_right=True)

        # Zoom / offset indicator bottom-right (mirrored in 3D stereo modes)
        meta_parts: list[str] = []
        if abs(self.zoom - 1.0) > 0.01:
            meta_parts.append(f"Zoom {self.zoom * 100:.0f}%")
        if self.offset_ms != 0:
            meta_parts.append(f"B offset {self.offset_ms:+d} ms")
        if meta_parts:
            meta_str = "  •  ".join(meta_parts)
            if self.mode in ("sbs_wipe", "binocular"):
                draw_badge(meta_str, cx0 + half_w - 10, cy0 + ch - 34, align_right=True, accent=True)
                draw_badge(meta_str, cx0 + cw - 10, cy0 + ch - 34, align_right=True, accent=True)
            else:
                draw_badge(meta_str, w - 10, h - 34, align_right=True, accent=True)

        # Center-top HUD toast (mirrored into both eyes in 3D stereo modes)
        if self.hud_text:
            hud_font = QFont(font)
            hud_font.setPointSize(11)
            hud_font.setBold(True)
            painter.setFont(hud_font)
            hfm = QFontMetrics(hud_font)
            tw = hfm.horizontalAdvance(self.hud_text) + 24
            th = hfm.height() + 12
            centers = (
                (cx0 + half_w // 2, cx0 + half_w + (cw - half_w) // 2)
                if self.mode in ("sbs_wipe", "binocular")
                else (w // 2,)
            )
            for cx in centers:
                rect = QRect(cx - tw // 2, cy0 + 46, tw, th)
                painter.setBrush(QColor(15, 23, 36, 220))
                painter.setPen(QPen(QColor(56, 189, 248, 200), 1))
                painter.drawRoundedRect(rect, 7, 7)
                painter.setPen(QColor(248, 250, 252))
                painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, self.hud_text)

        painter.end()


class CompareGLView(QOpenGLWidget):
    """Single OpenGL 3.3 compositor for N libmpv FBO streams."""

    _stream_frame_ready = pyqtSignal(int)
    gl_ready = pyqtSignal()
    gl_error = pyqtSignal(str)
    split_changed = pyqtSignal(float)
    zoom_changed = pyqtSignal(float)
    play_pause_requested = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(480, 270)
        self.setMouseTracking(True)

        self._streams: list[StreamSlot] = []
        self._gl_initialized: bool = False
        self._get_proc_addr_cb = None
        self._shader: QOpenGLShaderProgram | None = None
        self._vao: QOpenGLVertexArrayObject | None = None

        self.mode: str = "wipe"  # "wipe" | "sbs" | "flip"
        self.split_ratio: float = 0.5
        self.flip_index: int = 0
        self.zoom: float = 1.0
        self.pan_x: float = 0.0
        self.pan_y: float = 0.0

        self._dragging_wipe: bool = False
        self._dragging_pan: bool = False
        self._drag_last_pos: QPointF | None = None
        self._press_pos: QPointF | None = None

        self.overlay = CompareOverlay(self)
        self.overlay.setGeometry(self.rect())
        self.overlay.raise_()

        self._stream_frame_ready.connect(self._on_stream_frame, Qt.ConnectionType.QueuedConnection)

    def is_gl_ready(self) -> bool:
        return self._gl_initialized

    def attach_streams(self, streams: list[StreamSlot]) -> None:
        self._streams = streams
        if self._gl_initialized:
            self.makeCurrent()
            try:
                self._init_stream_contexts()
            finally:
                self.doneCurrent()
            self.update()

    def _init_stream_contexts(self) -> None:
        if self._get_proc_addr_cb is None:
            def _get_proc_addr(_ctx, name: bytes) -> int:
                gl_ctx = QOpenGLContext.currentContext()
                if gl_ctx is None:
                    return 0
                ptr = gl_ctx.getProcAddress(QByteArray(name))
                return int(ptr) if ptr else 0

            self._get_proc_addr_cb = mpv.MpvGlGetProcAddressFn(_get_proc_addr)

        for idx, slot in enumerate(self._streams):
            if slot.ctx is not None:
                continue
            try:
                ctx = mpv.MpvRenderContext(
                    slot.player,
                    "opengl",
                    opengl_init_params={"get_proc_address": self._get_proc_addr_cb},
                )
                ctx.update_cb = lambda i=idx: self._stream_frame_ready.emit(i)
                slot.ctx = ctx
                slot.dirty = True
            except Exception as exc:
                self.gl_error.emit(f"libmpv GL init failed for {slot.label}: {exc}")

    def initializeGL(self) -> None:
        self._shader = QOpenGLShaderProgram(self)
        if not self._shader.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, VERT_SHADER_SRC):
            self.gl_error.emit(f"Vertex shader error: {self._shader.log()}")
            return
        if not self._shader.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, FRAG_SHADER_SRC):
            self.gl_error.emit(f"Fragment shader error: {self._shader.log()}")
            return
        if not self._shader.link():
            self.gl_error.emit(f"Shader link error: {self._shader.log()}")
            return

        self._vao = QOpenGLVertexArrayObject(self)
        self._vao.create()

        self._gl_initialized = True
        if self._streams:
            self._init_stream_contexts()
        self.gl_ready.emit()

    def _on_stream_frame(self, idx: int) -> None:
        if 0 <= idx < len(self._streams):
            slot = self._streams[idx]
            if slot.ctx is not None:
                try:
                    slot.ctx.update()
                except Exception:
                    pass
                slot.dirty = True
                self.update()

    def _ensure_fbo(self, slot: StreamSlot, w: int, h: int) -> QOpenGLFramebufferObject:
        if slot.fbo is not None and slot.fbo.width() == w and slot.fbo.height() == h:
            return slot.fbo
        fmt = QOpenGLFramebufferObjectFormat()
        fmt.setInternalTextureFormat(gl.GL_RGBA8)
        slot.fbo = QOpenGLFramebufferObject(QSize(w, h), fmt)
        slot.dirty = True
        return slot.fbo

    def _render_dirty_streams(self, fbo_w: int, fbo_h: int) -> None:
        for slot in self._streams:
            if slot.ctx is None:
                continue
            fbo = self._ensure_fbo(slot, fbo_w, fbo_h)
            if slot.dirty:
                slot.dirty = False
                try:
                    slot.ctx.render(
                        flip_y=True,
                        block_for_target_time=False,
                        opengl_fbo={"w": fbo_w, "h": fbo_h, "fbo": int(fbo.handle())},
                    )
                except Exception:
                    pass

    def _effective_stream_ar(self, slot: StreamSlot) -> float:
        ar = slot.display_ar
        if ar <= 0.0:
            return 0.0
        # In 3D Dual-Eye Wipe, Full-SBS (e.g. 3840x1080 -> 3.56) and Half-SBS
        # (e.g. 1920x1080 -> 1.78) represent the same 16:9 per-eye display aspect ratio.
        if self.mode == "sbs_wipe" and ar > 2.4:
            return ar * 0.5
        return ar

    def _sync_stream_keepaspect(self) -> None:
        """Align differing resolutions with similar aspect ratios cleanly in 3D SBS modes."""
        if not self._streams:
            return
        if self.mode in ("sbs_wipe", "binocular"):
            ref_ar = self._effective_stream_ar(self._streams[0])
            for idx, slot in enumerate(self._streams):
                eff_ar = self._effective_stream_ar(slot)
                similar = (
                    idx == 0
                    or ref_ar <= 0.0
                    or eff_ar <= 0.0
                    or abs(eff_ar - ref_ar) / ref_ar <= 0.06
                )
                # Fill the normalized destination rect edge-to-edge when aspect ratios match
                # (within 6%) so differing resolutions (e.g. 4K vs 720p, or Full-SBS vs Half-SBS,
                # or mod16-cropped encodes) align pixel-for-pixel with zero stereo vertical shift.
                desired = "no" if similar else "yes"
                try:
                    if str(slot.player.keepaspect) != desired:
                        slot.player.keepaspect = desired
                        slot.dirty = True
                except Exception:
                    pass
        else:
            for slot in self._streams:
                try:
                    if str(slot.player.keepaspect) != "yes":
                        slot.player.keepaspect = "yes"
                        slot.dirty = True
                except Exception:
                    pass

    def _compute_stereo_rect(self, full_w: int, full_h: int) -> tuple[int, int, int, int]:
        """Compute centered destination rect (x, y, w, h) matching the reference aspect ratio."""
        if self.mode not in ("sbs_wipe", "binocular") or not self._streams:
            return (0, 0, full_w, full_h)
        ref_ar = self._effective_stream_ar(self._streams[0])
        if ref_ar <= 0.0:
            return (0, 0, full_w, full_h)
        win_ar = full_w / max(1.0, float(full_h))
        if abs(win_ar - ref_ar) / ref_ar <= 0.01:
            return (0, 0, full_w, full_h)
        if win_ar > ref_ar:
            dst_h = full_h
            dst_w = max(2, int(round(dst_h * ref_ar)))
            dst_x = (full_w - dst_w) // 2
            dst_y = 0
        else:
            dst_w = full_w
            dst_h = max(2, int(round(dst_w / ref_ar)))
            dst_x = 0
            dst_y = (full_h - dst_h) // 2
        # Keep width even so left/right eye halves are identical pixel widths
        dst_w = max(2, dst_w - (dst_w % 2))
        return (dst_x, dst_y, dst_w, dst_h)

    def paintGL(self) -> None:
        if not self._gl_initialized or self._shader is None or self._vao is None:
            return

        dpr = self.devicePixelRatioF()
        full_w = max(1, int(round(self.width() * dpr)))
        full_h = max(1, int(round(self.height() * dpr)))

        self._sync_stream_keepaspect()
        dst_x, dst_y, dst_w, dst_h = self._compute_stereo_rect(full_w, full_h)

        # Keep overlay's logical content_rect synced with the active stereo destination rect
        logical_rect = QRect(
            int(round(dst_x / dpr)),
            int(round((full_h - dst_y - dst_h) / dpr)),
            max(1, int(round(dst_w / dpr))),
            max(1, int(round(dst_h / dpr))),
        )
        if self.overlay.content_rect != logical_rect:
            self.overlay.content_rect = logical_rect
            self.overlay.update()

        # In side-by-side / binocular mode, each stream renders into half-width FBO;
        # in wipe, flip, and 3D dual-eye wipe, each stream renders at full destination width.
        if self.mode == "sbs" and len(self._streams) >= 2:
            fbo_w = max(1, full_w // 2)
            fbo_h = full_h
        elif self.mode == "binocular" and len(self._streams) >= 2:
            fbo_w = max(1, dst_w // 2)
            fbo_h = dst_h
        elif self.mode == "sbs_wipe":
            fbo_w = dst_w
            fbo_h = dst_h
        else:
            fbo_w = full_w
            fbo_h = full_h

        self._render_dirty_streams(fbo_w, fbo_h)

        # Composite into Qt's defaultFramebufferObject() (NEVER framebuffer 0!)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, int(self.defaultFramebufferObject()))
        gl.glDisable(gl.GL_DEPTH_TEST)
        gl.glDisable(gl.GL_BLEND)
        gl.glDisable(gl.GL_SCISSOR_TEST)
        gl.glViewport(0, 0, full_w, full_h)
        gl.glClearColor(0.04, 0.05, 0.07, 1.0)
        gl.glClear(gl.GL_COLOR_BUFFER_BIT)

        self._shader.bind()
        self._shader.setUniformValue("u_tex", 0)
        self._shader.setUniformValue("u_zoom", float(self.zoom))
        self._shader.setUniformValue("u_pan", float(self.pan_x), float(self.pan_y))
        self._shader.setUniformValue("u_uv_offset", 0.0, 0.0)
        self._shader.setUniformValue("u_uv_scale", 1.0, 1.0)
        self._vao.bind()
        gl.glActiveTexture(gl.GL_TEXTURE0)

        def draw_slot(slot: StreamSlot) -> None:
            if slot.fbo is None:
                return
            gl.glBindTexture(gl.GL_TEXTURE_2D, int(slot.fbo.texture()))
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR)
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR)
            gl.glDrawArrays(gl.GL_TRIANGLE_STRIP, 0, 4)

        if len(self._streams) >= 2 and self.mode == "wipe":
            split_px = max(0, min(full_w, int(round(self.split_ratio * full_w))))
            gl.glEnable(gl.GL_SCISSOR_TEST)
            if split_px > 0:
                gl.glViewport(0, 0, full_w, full_h)
                gl.glScissor(0, 0, split_px, full_h)
                draw_slot(self._streams[0])
            if split_px < full_w:
                gl.glViewport(0, 0, full_w, full_h)
                gl.glScissor(split_px, 0, full_w - split_px, full_h)
                draw_slot(self._streams[1])
            gl.glDisable(gl.GL_SCISSOR_TEST)
        elif len(self._streams) >= 2 and self.mode == "sbs_wipe":
            # Dual-eye stereo wipe inside the aspect-normalized stereo rect:
            # Left eye samples u: 0..0.5, Right eye samples u: 0.5..1.0.
            half_w = dst_w // 2
            right_w = dst_w - half_w
            gl.glEnable(gl.GL_SCISSOR_TEST)
            for eye_x, eye_w, u_off in ((dst_x, half_w, 0.0), (dst_x + half_w, right_w, 0.5)):
                self._shader.setUniformValue("u_uv_offset", u_off, 0.0)
                self._shader.setUniformValue("u_uv_scale", 0.5, 1.0)
                split_eye = max(0, min(eye_w, int(round(self.split_ratio * eye_w))))
                gl.glViewport(eye_x, dst_y, eye_w, dst_h)
                if split_eye > 0:
                    gl.glScissor(eye_x, dst_y, split_eye, dst_h)
                    draw_slot(self._streams[0])
                if split_eye < eye_w:
                    gl.glScissor(eye_x + split_eye, dst_y, eye_w - split_eye, dst_h)
                    draw_slot(self._streams[1])
            gl.glDisable(gl.GL_SCISSOR_TEST)
        elif len(self._streams) >= 2 and self.mode == "binocular":
            half_w = dst_w // 2
            gl.glViewport(dst_x, dst_y, half_w, dst_h)
            draw_slot(self._streams[0])
            gl.glViewport(dst_x + half_w, dst_y, dst_w - half_w, dst_h)
            draw_slot(self._streams[1])
        elif len(self._streams) >= 2 and self.mode == "sbs":
            half_w = full_w // 2
            gl.glViewport(0, 0, half_w, full_h)
            draw_slot(self._streams[0])
            gl.glViewport(half_w, 0, full_w - half_w, full_h)
            draw_slot(self._streams[1])
        elif self._streams:
            idx = min(self.flip_index, len(self._streams) - 1)
            gl.glViewport(0, 0, full_w, full_h)
            draw_slot(self._streams[idx])

        self._vao.release()
        self._shader.release()

    def set_mode(self, mode: str) -> None:
        if mode not in ("wipe", "sbs", "flip", "sbs_wipe", "binocular"):
            return
        self.mode = mode
        self.overlay.mode = mode
        for s in self._streams:
            s.dirty = True
        self.overlay.update()
        self.update()

    def set_flip_index(self, idx: int) -> None:
        if not self._streams:
            return
        self.flip_index = idx % len(self._streams)
        self.overlay.flip_index = self.flip_index
        self.overlay.update()
        self.update()

    def set_split_ratio(self, ratio: float) -> None:
        self.split_ratio = max(0.0, min(1.0, float(ratio)))
        self.overlay.split_ratio = self.split_ratio
        self.overlay.update()
        self.update()
        self.split_changed.emit(self.split_ratio)

    def reset_zoom_pan(self) -> None:
        self.zoom = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.overlay.zoom = 1.0
        self.overlay.update()
        self.update()
        self.zoom_changed.emit(1.0)

    def _clamp_pan(self) -> None:
        max_pan = max(0.0, (1.0 - 1.0 / self.zoom) * 0.5)
        self.pan_x = max(-max_pan, min(max_pan, self.pan_x))
        self.pan_y = max(-max_pan, min(max_pan, self.pan_y))

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.15 if delta > 0 else (1.0 / 1.15)
        self.zoom = max(1.0, min(8.0, self.zoom * factor))
        if self.zoom <= 1.01:
            self.zoom = 1.0
            self.pan_x = 0.0
            self.pan_y = 0.0
        else:
            self._clamp_pan()
        self.overlay.zoom = self.zoom
        self.overlay.update()
        self.update()
        self.zoom_changed.emit(self.zoom)
        event.accept()

    def _split_ratio_from_x(self, x: float) -> float:
        cr = self.overlay.content_rect
        cx0 = float(cr.x()) if (cr.isValid() and cr.width() > 0) else 0.0
        cw = float(cr.width()) if (cr.isValid() and cr.width() > 0) else max(1.0, float(self.width()))
        if self.mode == "sbs_wipe":
            half_w = max(1.0, cw * 0.5)
            rel = x - cx0
            local_x = rel - half_w if rel >= half_w else rel
            return max(0.0, min(1.0, local_x / half_w))
        return max(0.0, min(1.0, (x - cx0) / cw))

    def _near_wipe_handle(self, x: float, tol: float = 22.0) -> bool:
        cr = self.overlay.content_rect
        cx0 = cr.x() if (cr.isValid() and cr.width() > 0) else 0
        cw = cr.width() if (cr.isValid() and cr.width() > 0) else max(1, self.width())
        if self.mode == "wipe":
            return abs(x - (cx0 + self.split_ratio * cw)) <= tol
        if self.mode == "sbs_wipe":
            half_w = max(1, cw // 2)
            eye_x = self.split_ratio * half_w
            return abs(x - (cx0 + eye_x)) <= tol or abs(x - (cx0 + half_w + eye_x)) <= tol
        return False

    def mousePressEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        self._press_pos = pos
        self._drag_last_pos = pos
        is_wipe_mode = self.mode in ("wipe", "sbs_wipe")
        if event.button() == Qt.MouseButton.LeftButton:
            if is_wipe_mode and not (event.modifiers() & Qt.KeyboardModifier.ControlModifier):
                if self._near_wipe_handle(pos.x()) or (event.modifiers() & Qt.KeyboardModifier.ShiftModifier):
                    self._dragging_wipe = True
                    self.set_split_ratio(self._split_ratio_from_x(pos.x()))
                    event.accept()
                    return
            if self.zoom > 1.01:
                self._dragging_pan = True
                event.accept()
                return
            if is_wipe_mode:
                self._dragging_wipe = True
                self.set_split_ratio(self._split_ratio_from_x(pos.x()))
                event.accept()
                return
        elif event.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
            if self.zoom > 1.01:
                self._dragging_pan = True
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        if self._dragging_wipe:
            self.set_split_ratio(self._split_ratio_from_x(pos.x()))
            event.accept()
            return
        if self._dragging_pan and self._drag_last_pos is not None:
            view_w = max(1.0, float(self.width()) * (0.5 if self.mode in ("sbs", "sbs_wipe", "binocular") else 1.0))
            dx = (pos.x() - self._drag_last_pos.x()) / view_w
            dy = (pos.y() - self._drag_last_pos.y()) / max(1.0, float(self.height()))
            # Note: GL UV y=0 is bottom, Qt y=0 is top
            self.pan_x += dx / self.zoom
            self.pan_y -= dy / self.zoom
            self._clamp_pan()
            self._drag_last_pos = pos
            self.update()
            event.accept()
            return
        if self.mode in ("wipe", "sbs_wipe"):
            if self._near_wipe_handle(pos.x(), tol=18.0):
                self.setCursor(Qt.CursorShape.SplitHCursor)
            else:
                self.unsetCursor()
        else:
            self.unsetCursor()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        was_wipe = self._dragging_wipe
        was_pan = self._dragging_pan
        self._dragging_wipe = False
        self._dragging_pan = False
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self._press_pos is not None
            and (event.position() - self._press_pos).manhattanLength() < 4
            and not was_pan
        ):
            if not was_wipe or self.mode not in ("wipe", "sbs_wipe"):
                self.play_pause_requested.emit()
        self._press_pos = None
        self._drag_last_pos = None
        super().mouseReleaseEvent(event)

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
            for slot in self._streams:
                if slot.ctx is not None:
                    try:
                        slot.ctx.update_cb = None
                        slot.ctx.free()
                    except Exception:
                        pass
                    slot.ctx = None
                slot.fbo = None
            self._vao = None
            self._shader = None
        finally:
            self._gl_initialized = False
            self.doneCurrent()


class CompareWindow(QMainWindow):
    def __init__(self, paths: list[Path], hwdec: str = "auto-copy") -> None:
        super().__init__()
        self.setWindowTitle("SRT MPV Compare")
        self.setAcceptDrops(True)
        self.resize(1360, 820)
        self.setStyleSheet(
            "QMainWindow { background-color: #0d1016; color: #e2e8f0; }"
            "QWidget { color: #e2e8f0; }"
            "QPushButton { background: #181d27; border: 1px solid #2b3344; border-radius: 4px; padding: 4px 9px; font-size: 12px; }"
            "QPushButton:hover { background: #232a38; border-color: #3b465c; }"
            "QPushButton:checked { background: #1d4ed8; border-color: #38bdf8; color: #ffffff; }"
            "QLabel { color: #cbd5e1; font-size: 11px; }"
        )

        self._hwdec = hwdec
        self._closing = False
        self._paused = True
        self._rate = 1.0
        self._dragging_slider = False
        self._streams: list[StreamSlot] = []
        self._pending_paths: list[Path] = paths[:2]  # Ship 2-way first; stream list stays N-ready.
        self._last_drift_nudge = 0.0
        self._fit_pending: bool = False
        self._resizing_for_aspect: bool = False
        self._resize_axis_hint: str = "w"
        self._last_programmatic_resize: tuple[int, int] | None = None
        self._initial_fit_target: tuple[int, int] | None = None

        self._build_ui()
        self._bind_shortcuts()

        self._hud_timer = QTimer(self)
        self._hud_timer.setSingleShot(True)
        self._hud_timer.setInterval(1800)
        self._hud_timer.timeout.connect(self._clear_hud)

        self._aspect_resize_timer = QTimer(self)
        self._aspect_resize_timer.setSingleShot(True)
        self._aspect_resize_timer.setInterval(100)
        self._aspect_resize_timer.timeout.connect(self._snap_window_to_video_aspect)

        self._sync_timer = QTimer(self)
        self._sync_timer.setInterval(60)
        self._sync_timer.timeout.connect(self._tick_sync)
        self._sync_timer.start()

    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(4)
        self._root_layout = root

        self.gl_view = CompareGLView(self)
        self.gl_view.gl_ready.connect(self._on_gl_ready)
        self.gl_view.gl_error.connect(lambda msg: self._show_hud(msg))
        self.gl_view.play_pause_requested.connect(self.toggle_play)
        root.addWidget(self.gl_view, stretch=1)

        # Bottom controls panel (mirrored into both eyes in 3D SBS modes for zero-parallax viewing)
        self._controls_panel = QWidget(self)
        self._controls_panel.setMinimumWidth(0)
        self._controls_panel.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        ctrl_v = QVBoxLayout(self._controls_panel)
        ctrl_v.setContentsMargins(0, 0, 0, 0)
        ctrl_v.setSpacing(4)

        # Seek bar
        self.seek_slider = ClickSeekSlider(Qt.Orientation.Horizontal)
        self.seek_slider.setRange(0, 0)
        self.seek_slider.sliderPressed.connect(self._on_slider_pressed)
        self.seek_slider.sliderReleased.connect(self._on_slider_released)
        self.seek_slider.seek_clicked.connect(lambda ms: self.seek_all(ms / 1000.0))
        ctrl_v.addWidget(self.seek_slider)

        # Transport & mode bar
        self._bar_widget = QWidget(self._controls_panel)
        self._bar_widget.setMinimumWidth(0)
        self._bar_widget.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        bar = QHBoxLayout(self._bar_widget)
        bar.setContentsMargins(0, 0, 0, 0)
        bar.setSpacing(6)

        self.btn_play = QPushButton("Play")
        self.btn_play.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay))
        self.btn_play.clicked.connect(self.toggle_play)
        bar.addWidget(self.btn_play)

        self.btn_step_b = QPushButton("◀ Frame")
        self.btn_step_b.setToolTip("Best-effort step backward 1 frame (Ctrl+Left or ,)")
        self.btn_step_b.clicked.connect(lambda: self.step_frame(-1))
        bar.addWidget(self.btn_step_b)

        self.btn_step_f = QPushButton("Frame ▶")
        self.btn_step_f.setToolTip("Best-effort step forward 1 frame (Ctrl+Right or .)")
        self.btn_step_f.clicked.connect(lambda: self.step_frame(1))
        bar.addWidget(self.btn_step_f)

        self.time_label = QLabel("00:00.000 / 00:00.000")
        mono = QFont("monospace", 10)
        mono.setStyleHint(QFont.StyleHint.Monospace)
        self.time_label.setFont(mono)
        bar.addWidget(self.time_label)

        bar.addStretch(1)

        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        self.btn_wipe = QPushButton("Wipe (W)")
        self.btn_sbs = QPushButton("Side-by-Side (S)")
        self.btn_flip = QPushButton("A/B Flip (Tab)")
        self.btn_3d_wipe = QPushButton("3D Wipe (3)")
        self.btn_3d_wipe.setToolTip("Dual-eye stereo wipe for comparing two 3D SBS videos in 3D")
        self.btn_3d_binoc = QPushButton("3D Binoc (4)")
        self.btn_3d_binoc.setToolTip("Clean SBS binocular output (A in Left eye, B in Right eye)")
        for btn, mode in (
            (self.btn_wipe, "wipe"),
            (self.btn_sbs, "sbs"),
            (self.btn_flip, "flip"),
            (self.btn_3d_wipe, "sbs_wipe"),
            (self.btn_3d_binoc, "binocular"),
        ):
            btn.setCheckable(True)
            btn.clicked.connect(lambda _c, m=mode: self.set_mode(m))
            self.mode_group.addButton(btn)
            bar.addWidget(btn)
        self.btn_wipe.setChecked(True)

        self.btn_offset_dn = QPushButton("B -1f")
        self.btn_offset_dn.setToolTip("Nudge B offset earlier (Shift+Left or -)")
        self.btn_offset_dn.clicked.connect(lambda: self.nudge_b_offset(-1))
        bar.addWidget(self.btn_offset_dn)

        self.btn_offset_up = QPushButton("B +1f")
        self.btn_offset_up.setToolTip("Nudge B offset later (Shift+Right or =)")
        self.btn_offset_up.clicked.connect(lambda: self.nudge_b_offset(1))
        bar.addWidget(self.btn_offset_up)

        self.btn_reset_zoom = QPushButton("Reset Zoom (0)")
        self.btn_reset_zoom.clicked.connect(self.gl_view.reset_zoom_pan)
        bar.addWidget(self.btn_reset_zoom)

        self.btn_open = QPushButton("Open Pair...")
        self.btn_open.clicked.connect(self._open_pair_dialog)
        bar.addWidget(self.btn_open)

        ctrl_v.addWidget(self._bar_widget)

        controls_row = QHBoxLayout()
        controls_row.setContentsMargins(0, 0, 0, 0)
        controls_row.setSpacing(0)
        self._controls_mirror = SbsMirrorWidget(self._controls_panel, self)
        controls_row.addWidget(self._controls_panel, stretch=1)
        controls_row.addWidget(self._controls_mirror, stretch=1)
        root.addLayout(controls_row)

    def _bind_shortcuts(self) -> None:
        QShortcut(QKeySequence("Space"), self, self.toggle_play)
        QShortcut(QKeySequence("W"), self, lambda: self.set_mode("wipe"))
        QShortcut(QKeySequence("S"), self, lambda: self.set_mode("sbs"))
        QShortcut(QKeySequence("3"), self, lambda: self.set_mode("sbs_wipe"))
        QShortcut(QKeySequence("4"), self, lambda: self.set_mode("binocular"))
        QShortcut(QKeySequence("Tab"), self, self.toggle_flip)
        QShortcut(QKeySequence("1"), self, lambda: self._select_flip(0))
        QShortcut(QKeySequence("2"), self, lambda: self._select_flip(1))
        QShortcut(QKeySequence("Left"), self, lambda: self.seek_relative(-5.0))
        QShortcut(QKeySequence("Right"), self, lambda: self.seek_relative(5.0))
        QShortcut(QKeySequence("Ctrl+Left"), self, lambda: self.step_frame(-1))
        QShortcut(QKeySequence("Ctrl+Right"), self, lambda: self.step_frame(1))
        QShortcut(QKeySequence(","), self, lambda: self.step_frame(-1))
        QShortcut(QKeySequence("."), self, lambda: self.step_frame(1))
        QShortcut(QKeySequence("Shift+Left"), self, lambda: self.nudge_b_offset(-1))
        QShortcut(QKeySequence("Shift+Right"), self, lambda: self.nudge_b_offset(1))
        QShortcut(QKeySequence("-"), self, lambda: self.nudge_b_offset(-1))
        QShortcut(QKeySequence("="), self, lambda: self.nudge_b_offset(1))
        QShortcut(QKeySequence("["), self, lambda: self.step_rate(-1))
        QShortcut(QKeySequence("]"), self, lambda: self.step_rate(1))
        QShortcut(QKeySequence("0"), self, self.gl_view.reset_zoom_pan)
        QShortcut(QKeySequence("F"), self, self.toggle_fullscreen)
        QShortcut(QKeySequence("Escape"), self, lambda: self.showNormal() if self.isFullScreen() else None)

    def _show_hud(self, text: str) -> None:
        self.gl_view.overlay.hud_text = text
        self.gl_view.overlay.update()
        self._hud_timer.start()

    def _clear_hud(self) -> None:
        self.gl_view.overlay.hud_text = ""
        self.gl_view.overlay.update()

    def _on_gl_ready(self) -> None:
        if self._pending_paths:
            paths = list(self._pending_paths)
            self._pending_paths.clear()
            self.load_videos(paths)

    def _destroy_streams(self) -> None:
        self.gl_view.shutdown_gl()
        for slot in self._streams:
            try:
                slot.player.terminate()
            except Exception:
                pass
        self._streams.clear()

    def load_videos(self, paths: list[Path]) -> None:
        valid = [p.resolve() for p in paths if p.is_file()][:2]
        if not valid:
            return
        if not self.gl_view.is_gl_ready():
            self._pending_paths = valid
            return

        # Re-create players cleanly if reloading
        if self._streams:
            self.gl_view.makeCurrent()
            try:
                for slot in self._streams:
                    if slot.ctx is not None:
                        try:
                            slot.ctx.update_cb = None
                            slot.ctx.free()
                        except Exception:
                            pass
                        slot.ctx = None
                    slot.fbo = None
            finally:
                self.gl_view.doneCurrent()
            for slot in self._streams:
                try:
                    slot.player.terminate()
                except Exception:
                    pass
            self._streams.clear()

        labels = ("A", "B", "C", "D")
        for idx, p in enumerate(valid):
            player = mpv.MPV(
                vo="libmpv",
                hwdec=self._hwdec,
                keep_open="yes",
                idle="yes",
                osc=False,
                osd_level=0,
                sub_auto="no",
                sid="no",
                audio="auto" if idx == 0 else "no",
                pause=True,
                speed=self._rate,
                input_default_bindings=False,
                input_vo_keyboard=False,
            )
            slot = StreamSlot(label=labels[idx], path=p, player=player)
            self._streams.append(slot)

        self.gl_view.attach_streams(self._streams)
        self._paused = True
        self._fit_pending = True
        self._initial_fit_target = None
        self._update_play_button()

        for slot in self._streams:
            slot.player.play(str(slot.path))

        names = " vs ".join(s.path.name for s in self._streams)
        self.setWindowTitle(f"Compare: {names} — SRT MPV Compare")
        self._show_hud("Loaded paused (Space to play • Drag divider • Wheel to zoom)")

    def _shorter_duration(self) -> float:
        durs = [s.duration for s in self._streams if s.duration > 0]
        return min(durs) if durs else 0.0

    def _tick_sync(self) -> None:
        if self._closing or not self._streams:
            return

        labels: list[str] = []
        for slot in self._streams:
            try:
                dur = slot.player.duration
                if dur:
                    slot.duration = float(dur)
                pos = slot.player.time_pos
                if pos is not None:
                    slot.time_pos = float(pos)
                vp = slot.player.video_params
                if isinstance(vp, dict):
                    vw = int(vp.get("dw") or vp.get("w") or 0)
                    vh = int(vp.get("dh") or vp.get("h") or 0)
                    try:
                        rot = int(vp.get("rotate") or 0) % 360
                    except (TypeError, ValueError):
                        rot = 0
                    if rot in (90, 270):
                        vw, vh = vh, vw
                    if vw > 0 and vh > 0:
                        slot.width = vw
                        slot.height = vh
                        new_ar = vw / float(vh)
                        if abs(new_ar - slot.display_ar) > 1e-4:
                            slot.display_ar = new_ar
                            self.gl_view.update()
                            if self._fit_pending and slot is self._streams[0]:
                                self._fit_window_to_video()
                fps = slot.player.estimated_vf_fps or slot.player.container_fps
                if fps:
                    slot.fps = float(fps)
            except Exception:
                pass
            res = f"{slot.width}×{slot.height}" if slot.width and slot.height else "..."
            labels.append(f"{slot.label}: {slot.path.name} ({res})  {fmt_time_ms(slot.time_pos)}")

        self.gl_view.overlay.labels = labels
        b_off_ms = int(round(self._streams[1].offset_sec * 1000.0)) if len(self._streams) >= 2 else 0
        self.gl_view.overlay.offset_ms = b_off_ms
        self.gl_view.overlay.update()

        master = self._streams[0]
        max_dur = self._shorter_duration()
        if max_dur > 0:
            max_ms = int(round(max_dur * 1000.0))
            if self.seek_slider.maximum() != max_ms:
                self.seek_slider.setRange(0, max_ms)
            if not self._dragging_slider:
                self.seek_slider.setValue(min(max_ms, max(0, int(round(master.time_pos * 1000.0)))))
            self.time_label.setText(f"{fmt_time_ms(master.time_pos)} / {fmt_time_ms(max_dur)}")

            # Stop at shorter clip's endpoint so neither side freezes silently while the other runs
            if not self._paused and master.time_pos >= max_dur - 0.04:
                self.set_paused(True)
                self.seek_all(max_dur)
                self._show_hud("Reached end of shorter clip")
                return

        # Follower drift correction during playback
        if not self._paused and len(self._streams) >= 2:
            now = time.monotonic()
            for follower in self._streams[1:]:
                target_t = max(0.0, master.time_pos + follower.offset_sec)
                drift = follower.time_pos - target_t
                try:
                    if abs(drift) > 0.12 and (now - self._last_drift_nudge) > 0.4:
                        follower.player.command("seek", target_t, "absolute+exact")
                        follower.player.speed = self._rate
                        self._last_drift_nudge = now
                    elif abs(drift) > 0.015:
                        # Subtle +/-1% speed trim to pull follower smoothly back in sync
                        trim = -0.01 if drift > 0 else 0.01
                        follower.player.speed = max(0.1, self._rate * (1.0 + trim))
                    else:
                        if abs(float(follower.player.speed or self._rate) - self._rate) > 1e-4:
                            follower.player.speed = self._rate
                except Exception:
                    pass

    def _update_play_button(self) -> None:
        if self._paused:
            self.btn_play.setText("Play")
            self.btn_play.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay))
        else:
            self.btn_play.setText("Pause")
            self.btn_play.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPause))

    def set_paused(self, paused: bool) -> None:
        self._paused = paused
        for slot in self._streams:
            try:
                slot.player.pause = paused
                slot.player.speed = self._rate
            except Exception:
                pass
        if paused and self._streams:
            # Align all streams to master's timestamp when pausing (best-effort)
            self.seek_all(self._streams[0].time_pos)
        self._update_play_button()

    def toggle_play(self) -> None:
        if not self._streams:
            return
        self.set_paused(not self._paused)

    def seek_all(self, target_sec: float) -> None:
        if not self._streams:
            return
        max_dur = self._shorter_duration()
        if max_dur > 0:
            target_sec = max(0.0, min(max_dur, target_sec))
        else:
            target_sec = max(0.0, target_sec)
        for slot in self._streams:
            t = max(0.0, target_sec + slot.offset_sec)
            try:
                slot.player.command("seek", t, "absolute+exact")
            except Exception:
                pass

    def seek_relative(self, delta_sec: float) -> None:
        if not self._streams:
            return
        self.seek_all(self._streams[0].time_pos + delta_sec)

    def step_frame(self, direction: int) -> None:
        """Best-effort frame step: compute target timestamp from A and exact-seek all streams."""
        if not self._streams:
            return
        if not self._paused:
            self.set_paused(True)
        master = self._streams[0]
        fps = master.fps if master.fps > 1.0 else 30.0
        step_sec = (1.0 / fps) * direction
        target = max(0.0, master.time_pos + step_sec)
        self.seek_all(target)
        self._show_hud(f"Step {'+1' if direction > 0 else '-1'}f ({fmt_time_ms(target)}) [best-effort]")

    def nudge_b_offset(self, frames: int) -> None:
        if len(self._streams) < 2:
            return
        b = self._streams[1]
        fps = self._streams[0].fps if self._streams[0].fps > 1.0 else 30.0
        b.offset_sec += (1.0 / fps) * frames
        self.seek_all(self._streams[0].time_pos)
        self._show_hud(f"B offset: {int(round(b.offset_sec * 1000.0)):+d} ms")

    def step_rate(self, direction: int) -> None:
        idx = min(range(len(PLAYBACK_RATES)), key=lambda i: abs(PLAYBACK_RATES[i] - self._rate))
        new_idx = max(0, min(len(PLAYBACK_RATES) - 1, idx + direction))
        self._rate = PLAYBACK_RATES[new_idx]
        for slot in self._streams:
            try:
                slot.player.speed = self._rate
            except Exception:
                pass
        self._show_hud(f"Speed: {self._rate:g}x")

    def set_mode(self, mode: str) -> None:
        self.gl_view.set_mode(mode)
        self.btn_wipe.setChecked(mode == "wipe")
        self.btn_sbs.setChecked(mode == "sbs")
        self.btn_flip.setChecked(mode == "flip")
        self.btn_3d_wipe.setChecked(mode == "sbs_wipe")
        self.btn_3d_binoc.setChecked(mode == "binocular")
        self._controls_mirror.set_sbs_enabled(mode in ("sbs_wipe", "binocular"))
        label = {
            "wipe": "Mode: Wipe",
            "sbs": "Mode: Side-by-Side",
            "flip": "Mode: A/B Flip",
            "sbs_wipe": "Mode: 3D Dual-Eye Stereo Wipe",
            "binocular": "Mode: 3D Binocular SBS (A=Left, B=Right)",
        }[mode]
        self._show_hud(label)
        self._snap_window_to_video_aspect()

    def _target_viewport_ar(self) -> float | None:
        if not self._streams:
            return None
        base_ar = self.gl_view._effective_stream_ar(self._streams[0])
        if base_ar <= 0.0:
            return None
        if self.gl_view.mode == "sbs" and len(self._streams) >= 2:
            return base_ar * 2.0
        return base_ar

    def _chrome_size(self) -> tuple[int, int]:
        m = self._root_layout.contentsMargins()
        spacing = max(0, self._root_layout.spacing())
        chrome_w = m.left() + m.right()
        ctrl_h = self._controls_panel.sizeHint().height() if not self._controls_panel.isHidden() else 0
        rows = 1 + (1 if ctrl_h > 0 else 0)
        chrome_h = m.top() + m.bottom() + ctrl_h + spacing * (rows - 1)
        return (chrome_w, chrome_h)

    def _apply_viewport_size(self, target_vw: int, target_vh: int, center: bool = False) -> None:
        screen = self.screen() or (self.windowHandle().screen() if self.windowHandle() else None)
        if screen is None:
            return
        avail = screen.availableGeometry()
        self._aspect_resize_timer.stop()
        chrome_w, chrome_h = self._chrome_size()
        max_vw = max(480, avail.width() - chrome_w)
        max_vh = max(270, avail.height() - chrome_h)
        scale = min(1.0, max_vw / float(max(1, target_vw)), max_vh / float(max(1, target_vh)))
        vw = max(480, int(round(target_vw * scale)))
        vh = max(270, int(round(target_vh * scale)))
        target_w = min(avail.width(), vw + chrome_w)
        target_h = min(avail.height(), vh + chrome_h)

        if abs(target_w - self.width()) <= 2 and abs(target_h - self.height()) <= 2:
            return

        self._resizing_for_aspect = True
        self._last_programmatic_resize = (target_w, target_h)
        try:
            self.resize(target_w, target_h)
            if center:
                x = avail.x() + max(0, (avail.width() - target_w) // 2)
                y = avail.y() + max(0, (avail.height() - target_h) // 2)
                self.move(x, y)
        finally:
            self._resizing_for_aspect = False

    def _verify_initial_fit(self) -> None:
        target = self._initial_fit_target
        self._initial_fit_target = None
        if target is None or self._closing or self.isFullScreen() or self.isMaximized():
            return
        self._apply_viewport_size(target[0], target[1], center=False)

    def _fit_window_to_video(self) -> None:
        if self._closing or self.isFullScreen() or self.isMaximized() or not self._streams:
            self._fit_pending = False
            return
        master = self._streams[0]
        ar = self._target_viewport_ar()
        if master.width <= 0 or master.height <= 0 or ar is None:
            return
        self._fit_pending = False
        target_vh = master.height
        target_vw = int(round(target_vh * ar))
        self._initial_fit_target = (target_vw, target_vh)
        self._apply_viewport_size(target_vw, target_vh, center=True)
        QTimer.singleShot(150, self._verify_initial_fit)

    def _snap_window_to_video_aspect(self) -> None:
        if self._closing or self._resizing_for_aspect or self.isFullScreen() or self.isMaximized():
            return
        ar = self._target_viewport_ar()
        if ar is None:
            return
        cur_vw = max(1, self.gl_view.width())
        cur_vh = max(1, self.gl_view.height())
        if abs((cur_vw / cur_vh) - ar) / ar < 0.008:
            return
        if self._resize_axis_hint == "h":
            target_vh = cur_vh
            target_vw = max(1, int(round(cur_vh * ar)))
        else:
            target_vw = cur_vw
            target_vh = max(1, int(round(cur_vw / ar)))
        self._apply_viewport_size(target_vw, target_vh, center=False)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        if self._closing or self._resizing_for_aspect or self.isFullScreen() or self.isMaximized():
            return
        if self._target_viewport_ar() is None:
            return
        old = event.oldSize()
        new = event.size()
        if self._last_programmatic_resize is not None:
            exp_w, exp_h = self._last_programmatic_resize
            self._last_programmatic_resize = None
            if abs(new.width() - exp_w) <= 2 and abs(new.height() - exp_h) <= 2:
                return
        if old.isValid():
            dw = abs(new.width() - old.width())
            dh = abs(new.height() - old.height())
            if dw != dh:
                self._resize_axis_hint = "w" if dw > dh else "h"
        self._aspect_resize_timer.start()

    def toggle_flip(self) -> None:
        if self.gl_view.mode != "flip":
            self.set_mode("flip")
        else:
            self.gl_view.set_flip_index(self.gl_view.flip_index + 1)
            lbl = self._streams[self.gl_view.flip_index].label if self._streams else "?"
            self._show_hud(f"Showing: {lbl}")

    def _select_flip(self, idx: int) -> None:
        if self.gl_view.mode != "flip":
            self.set_mode("flip")
        self.gl_view.set_flip_index(idx)
        if 0 <= idx < len(self._streams):
            self._show_hud(f"Showing: {self._streams[idx].label}")

    def toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def _on_slider_pressed(self) -> None:
        self._dragging_slider = True

    def _on_slider_released(self) -> None:
        self._dragging_slider = False
        self.seek_all(self.seek_slider.value() / 1000.0)

    def _open_pair_dialog(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Select 2 Videos to Compare",
            str(Path.home()),
            "Videos (*.mp4 *.mkv *.webm *.mov *.avi *.m4v *.ts *.flv *.wmv *.mpg *.mpeg);;All Files (*)",
        )
        if len(files) >= 2:
            self.load_videos([Path(f) for f in files[:2]])

    def _extract_video_urls(self, mime) -> list[Path]:
        if not mime.hasUrls():
            return []
        vids: list[Path] = []
        for url in mime.urls():
            if not url.isLocalFile():
                continue
            p = Path(url.toLocalFile())
            if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
                vids.append(p)
        return vids

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if self._extract_video_urls(event.mimeData()):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event: QDragMoveEvent) -> None:
        if self._extract_video_urls(event.mimeData()):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        vids = self._extract_video_urls(event.mimeData())
        if len(vids) >= 2:
            event.acceptProposedAction()
            self.load_videos(vids[:2])
        elif len(vids) == 1 and len(self._streams) >= 1:
            event.acceptProposedAction()
            # Replace B while keeping A
            self.load_videos([self._streams[0].path, vids[0]])
        else:
            event.ignore()

    def closeEvent(self, event: QCloseEvent) -> None:
        self._closing = True
        self._sync_timer.stop()
        self._hud_timer.stop()
        self._aspect_resize_timer.stop()
        self._destroy_streams()
        super().closeEvent(event)


def main() -> None:
    parser = argparse.ArgumentParser(description="Synchronized multi-video comparison tool (FBO OpenGL compositor).")
    parser.add_argument("files", nargs="*", type=Path, help="Video files to compare (2 files)")
    parser.add_argument("--hwdec", default="auto-copy", help="libmpv hwdec mode (default: auto-copy)")
    args = parser.parse_args()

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

    win = CompareWindow(paths=args.files, hwdec=args.hwdec)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
