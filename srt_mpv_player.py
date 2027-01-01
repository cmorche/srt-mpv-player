#!/usr/bin/env python3
import argparse
import array
import bisect
import ctypes
import gc
import json
import locale
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

try:
    import fcntl
except ImportError:
    fcntl = None  # Windows

try:
    import msvcrt
except ImportError:
    msvcrt = None

if os.environ.get("WAYLAND_DISPLAY") and not os.environ.get("QT_QPA_PLATFORM"):
    os.environ["QT_QPA_PLATFORM"] = "wayland"

if sys.platform == "win32":
    _base = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
    os.environ["PATH"] = os.pathsep.join([str(_base), str(_base.parent), os.environ.get("PATH", "")])

_SUBPROC_FLAGS = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from srt_mpv.hdr import (
    HDR_MODES,
    HDR_SCREENSHOT_MODES,
    TARGET_PEAK_PRESETS,
    TONE_MAPPING_CURVES,
    apply_hdr_to_mpv,
    detect_hdr_format,
    is_hdr_badge,
)
from srt_mpv.platform_utils import ResourceMonitor, TranscriptionLock, infer_gpu_vendor
from srt_mpv.sbs_hud import SBS_MODES, SBS_NAME_RE, SbsCanvasHud, detect_sbs_video
from srt_mpv.shaders import (
    MUTUALLY_EXCLUSIVE_SCALERS,
    SHADER_PRESET_MAP,
    SHADER_PRESETS,
    apply_shaders_to_mpv,
)
from srt_mpv.subtitles import (
    Cue,
    _to_ms,
    embed_srt_in_video,
    export_subtitles_and_embed,
    fallback_subtitled_dir,
    find_matching_srt,
    fmt_srt_time,
    fmt_time,
    parse_srt,
    write_srt_atomic,
)

from PyQt6.QtCore import (
    QByteArray,
    QEvent,
    QMetaType,
    QObject,
    QPoint,
    QPointF,
    QRect,
    QRectF,
    QSettings,
    QSize,
    Qt,
    QThread,
    QTimer,
    QUrl,
    pyqtClassInfo,
    pyqtProperty,
    pyqtSignal,
    pyqtSlot,
)
from PyQt6.QtGui import (
    QCloseEvent,
    QColor,
    QContextMenuEvent,
    QDragEnterEvent,
    QDragMoveEvent,
    QDropEvent,
    QFont,
    QIcon,
    QImage,
    QKeyEvent,
    QKeySequence,
    QMouseEvent,
    QOpenGLContext,
    QPainter,
    QPaintEvent,
    QPen,
    QPixmap,
    QPixmapCache,
    QPolygonF,
    QRegion,
    QResizeEvent,
    QShortcut,
    QShowEvent,
    QSurfaceFormat,
    QWheelEvent,
)
from PyQt6.QtOpenGLWidgets import QOpenGLWidget
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QKeySequenceEdit,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QStyle,
    QStyleOptionSlider,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

try:
    import mpv
except (ImportError, OSError) as exc:
    hint = (
        "Place libmpv-2.dll (or mpv-2.dll) next to srt_mpv_player.py or on PATH, and run: pip install python-mpv"
        if sys.platform == "win32"
        else "Install with: sudo dnf install -y mpv-libs && pip install --user --break-system-packages python-mpv"
    )
    sys.stderr.write(f"Failed to load python-mpv / libmpv ({exc}).\n{hint}\n")
    sys.exit(1)

try:
    from PyQt6.QtDBus import (
        QDBusAbstractAdaptor,
        QDBusArgument,
        QDBusConnection,
        QDBusMessage,
        QDBusObjectPath,
    )

    HAS_QT_DBUS = True
except ImportError:
    HAS_QT_DBUS = False

try:
    from PyQt6.QtNetwork import QLocalServer, QLocalSocket

    HAS_QT_NETWORK = True
except ImportError:
    HAS_QT_NETWORK = False

_LIBC_MALLOC_TRIM = None
if sys.platform.startswith("linux"):
    try:
        _libc = ctypes.CDLL("libc.so.6")
        _libc.malloc_trim.argtypes = [ctypes.c_size_t]
        _libc.malloc_trim.restype = ctypes.c_int
        _LIBC_MALLOC_TRIM = _libc.malloc_trim
    except Exception:
        _LIBC_MALLOC_TRIM = None


def _release_os_memory() -> None:
    """Release unused Python/Qt caches and return free heap pages to the OS."""
    try:
        QPixmapCache.clear()
    except Exception:
        pass
    gc.collect()
    if _LIBC_MALLOC_TRIM is not None:
        try:
            _LIBC_MALLOC_TRIM(0)
        except Exception:
            pass


_REMOVABLE_PREFIXES: tuple[str, ...] = ("/run/media/", "/media/", "/mnt/")
_IO_ERROR_SUBSTRINGS: tuple[str, ...] = (
    "input/output error",
    "no such device",
    "no such file or directory",
    "error reading",
    "stream ended unexpectedly",
    "reading failed",
    "i/o error",
    "host is down",
    "stale file handle",
)


def _is_removable_path(path: Path | None) -> bool:
    if path is None or sys.platform == "win32":
        return False
    return str(path).startswith(_REMOVABLE_PREFIXES)


def _is_io_read_error(msg: str) -> bool:
    low = msg.lower()
    return any(tok in low for tok in _IO_ERROR_SUBSTRINGS)


def _create_slim_mpv(**base_kwargs) -> mpv.MPV:
    """Create a low-memory libmpv instance with unused Lua scripts disabled and bounded buffers."""
    slim_core = {
        "load_scripts": False,
        "ytdl": False,
        "load_stats_overlay": False,
        "load_auto_profiles": "no",
        "demuxer_max_bytes": "12MiB",
        "demuxer_max_back_bytes": "4MiB",
        "demuxer_readahead_secs": 3,
        "demuxer_donate_buffer": False,
        "vd_lavc_threads": 2,
        "hwdec_extra_frames": 2,
    }
    slim_modern = {
        "load_console": False,
        "load_commands": False,
        "load_context_menu": False,
        "load_positioning": False,
        "load_select": False,
    }
    for extra in ({**slim_core, **slim_modern}, slim_core, {}):
        try:
            return mpv.MPV(**base_kwargs, **extra)
        except (AttributeError, TypeError, ValueError):
            continue
    return mpv.MPV(**base_kwargs)


SRT_TIME_RE = re.compile(
    r"(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})"
)
WCPP_LINE_RE = re.compile(
    r"^\[\s*(\d{2}):(\d{2}):(\d{2})\.(\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})\.(\d{3})\s*\]\s*(.*)$"
)
VULKAN_DEV_RE = re.compile(r"ggml_vulkan:\s+\d+\s*=\s*([^|(\n]+)")
CUDA_HIP_INIT_RE = re.compile(r"ggml_cuda_init:\s+found\s+\d+\s+(CUDA|ROCm)\s+devices", re.IGNORECASE)
SYCL_INIT_RE = re.compile(r"ggml_sycl_init:\s+found\s+\d+\s+SYCL\s+devices", re.IGNORECASE)
DEVICE0_RE = re.compile(r"^\s*Device\s+0:\s+([^,\n]+)")
SYCL_TABLE_DEV_RE = re.compile(r"^\s*\|\s*0\s*\|[^|]*\|[^|]*\|\s*([^|\n]+)")
BACKEND_GPU_RE = re.compile(r"whisper_backend_init_gpu:\s+using\s+([A-Za-z0-9_-]+)\s+backend")
TAG_RE = re.compile(r"<[^>]+>|\{[^}]+\}")

AUDIO_EXTS = {".mp3", ".flac", ".ogg", ".opus", ".wav", ".m4a", ".aac", ".wma"}
VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v", ".ts", ".flv", ".wmv", ".mpg", ".mpeg"}
MEDIA_EXTS = AUDIO_EXTS | VIDEO_EXTS
PLAYBACK_RATES = (0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0)
VIDEO_ZOOM_PRESETS = (50, 75, 100, 125, 150)

MPRIS_SERVICE = "org.mpris.MediaPlayer2.srt_mpv_player"
MPRIS_PATH = "/org/mpris/MediaPlayer2"

def _natural_sort_key(name: str) -> list[tuple[int, int | str]]:
    parts = re.split(r"(\d+)", name.lower())
    return [(0, int(p)) if p.isdigit() else (1, p) for p in parts if p]


def _parse_timestamp_ms(text: str) -> int | None:
    s = text.strip()
    if not s:
        return None
    parts = s.split(":")
    try:
        if len(parts) == 1:
            sec = float(parts[0])
            return max(0, int(round(sec * 1000))) if sec >= 0 else None
        if len(parts) == 2:
            mins = int(parts[0])
            sec = float(parts[1])
            return max(0, int(round((mins * 60.0 + sec) * 1000))) if mins >= 0 and sec >= 0 else None
        if len(parts) == 3:
            hrs = int(parts[0])
            mins = int(parts[1])
            sec = float(parts[2])
            if hrs >= 0 and 0 <= mins < 60 and sec >= 0:
                return max(0, int(round((hrs * 3600.0 + mins * 60.0 + sec) * 1000)))
    except ValueError:
        return None
    return None


DEFAULT_HOTKEYS: dict[str, str] = {
    "play_pause": "Space",
    "seek_back": "Left",
    "seek_fwd": "Right",
    "frame_back": "Ctrl+Left",
    "frame_fwd": "Ctrl+Right",
    "prev_cue": "Alt+Left",
    "next_cue": "Alt+Right",
    "prev_chapter": "Shift+Left",
    "next_chapter": "Shift+Right",
    "prev_file": "PgUp",
    "next_file": "PgDown",
    "offset_back": "Z",
    "offset_fwd": "X",
    "toggle_subs": "V",
    "toggle_sidebar": "T",
    "toggle_mute": "M",
    "toggle_keep_top": "K",
    "toggle_loop": "Ctrl+L",
    "rotate_cw": "R",
    "toggle_stats": "I",
    "jump_to_time": "Ctrl+G",
    "reveal_file": "L",
    "screenshot": "S",
    "fullscreen": "F",
    "fs_controls": "C",
    "minimal_view": "H",
    "speed_down": "[",
    "speed_up": "]",
    "font_up": "=",
    "font_down": "-",
    "open_file": "Ctrl+O",
    "filter_transcript": "Ctrl+F",
    "copy_subtitle": "Ctrl+C",
    "edit_cue": "F2",
    "undo_edit": "Ctrl+Z",
    "redo_edit": "Ctrl+Shift+Z",
    "open_settings": "Ctrl+,",
}

HOTKEY_LABELS: list[tuple[str, str]] = [
    ("play_pause", "Play / Pause"),
    ("seek_back", "Seek Backward"),
    ("seek_fwd", "Seek Forward"),
    ("frame_back", "Step Backward 1 Frame"),
    ("frame_fwd", "Step Forward 1 Frame"),
    ("prev_cue", "Previous Subtitle Cue"),
    ("next_cue", "Next Subtitle Cue"),
    ("prev_chapter", "Previous Chapter"),
    ("next_chapter", "Next Chapter"),
    ("prev_file", "Previous Media File in Folder"),
    ("next_file", "Next Media File in Folder"),
    ("offset_back", "Subtitle Offset Earlier"),
    ("offset_fwd", "Subtitle Offset Later"),
    ("toggle_subs", "Show / Hide Subtitles"),
    ("toggle_sidebar", "Toggle Transcript Sidebar"),
    ("toggle_mute", "Mute / Unmute"),
    ("toggle_keep_top", "Keep on Top While Playing"),
    ("toggle_loop", "Loop Current File"),
    ("rotate_cw", "Rotate Video 90° CW"),
    ("toggle_stats", "Toggle Media Stats Overlay"),
    ("jump_to_time", "Jump to Timestamp"),
    ("reveal_file", "Open File Location (Select File)"),
    ("screenshot", "Save Screenshot"),
    ("fullscreen", "Toggle Fullscreen"),
    ("fs_controls", "Peek Controls (Fullscreen)"),
    ("minimal_view", "Toggle Minimal View"),
    ("speed_down", "Decrease Playback Speed"),
    ("speed_up", "Increase Playback Speed"),
    ("font_up", "Increase Subtitle Font Size"),
    ("font_down", "Decrease Subtitle Font Size"),
    ("open_file", "Open Media File"),
    ("filter_transcript", "Filter Transcript"),
    ("copy_subtitle", "Copy Active Subtitle"),
    ("edit_cue", "Edit Selected Cue Inline"),
    ("undo_edit", "Undo Inline SRT Edit"),
    ("redo_edit", "Redo Inline SRT Edit"),
    ("open_settings", "Open Settings"),
]

SRT_EXPORT_MODES: list[tuple[str, str]] = [
    ("same_or_fallback", "Same folder as media (fallback to Subtitled dir)"),
    ("always_fallback", "Always save to Subtitled dir"),
    ("none", "Do not auto-save SRT (memory only)"),
]

VIDEO_EMBED_MODES: list[tuple[str, str]] = [
    ("embed_suffix", "Embed into <name>_subtitled.<ext>"),
    ("srt_only", "External .srt only (skip ffmpeg remux)"),
]

def event_to_keyseqs(event: QKeyEvent) -> list[QKeySequence]:
    key = event.key()
    if key in (
        Qt.Key.Key_Control,
        Qt.Key.Key_Shift,
        Qt.Key.Key_Alt,
        Qt.Key.Key_Meta,
        Qt.Key.Key_unknown,
    ):
        return []
    seqs = [QKeySequence(event.keyCombination())]
    mods = event.modifiers()
    if mods == Qt.KeyboardModifier.ShiftModifier and 0x20 <= key <= 0x7E and not (0x41 <= key <= 0x5A):
        seqs.append(QKeySequence(key))
    return seqs

PNG_SAFE_CHUNKS = {
    b"IHDR",
    b"PLTE",
    b"IDAT",
    b"IEND",
    b"tRNS",
    b"gAMA",
    b"cHRM",
    b"sRGB",
    b"iCCP",
    b"pHYs",
    b"cICP",
    b"mDCv",
    b"mDCV",
    b"cLLi",
    b"cLLI",
}


def parse_resolution(spec: str) -> tuple[int, int]:
    m = re.fullmatch(r"\s*(\d{3,4})\s*[xX]\s*(\d{3,4})\s*", spec)
    if not m:
        return (1920, 1080)
    w = max(640, min(3840, int(m.group(1))))
    h = max(360, min(2160, int(m.group(2))))
    return (w, h)


def strip_png_metadata(path: Path) -> None:
    """Remove all tEXt/zTXt/iTXt/eXIf/tIME ancillary metadata chunks from a PNG in-place."""
    try:
        raw = path.read_bytes()
    except OSError:
        return
    if len(raw) < 8 or raw[:8] != b"\x89PNG\r\n\x1a\n":
        return

    out = bytearray(raw[:8])
    pos = 8
    stripped = False
    n = len(raw)
    while pos + 12 <= n:
        length = struct.unpack(">I", raw[pos : pos + 4])[0]
        ctype = raw[pos + 4 : pos + 8]
        end = pos + 12 + length
        if end > n:
            return
        if ctype in PNG_SAFE_CHUNKS:
            out.extend(raw[pos:end])
        else:
            stripped = True
        pos = end
        if ctype == b"IEND":
            break

    if stripped:
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        try:
            tmp.write_bytes(out)
            os.replace(tmp, path)
        except OSError:
            tmp.unlink(missing_ok=True)


def load_app_icon() -> QIcon:
    candidates = [
        Path.home() / ".local" / "share" / "icons" / "hicolor" / "scalable" / "apps" / "srt-mpv-player.svg",
        Path.home() / ".local" / "share" / "icons" / "hicolor" / "256x256" / "apps" / "srt-mpv-player.png",
    ]
    for p in candidates:
        if p.is_file():
            icon = QIcon(str(p))
            if not icon.isNull():
                return icon

    img = QImage(256, 256, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(Qt.GlobalColor.transparent)
    painter = QPainter(img)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(QPen(QColor("#38bdf8"), 6))
        painter.setBrush(QColor("#111827"))
        painter.drawRoundedRect(QRectF(12, 12, 232, 232), 44, 44)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#38bdf8"))
        tri = QPolygonF([QPointF(92, 62), QPointF(92, 154), QPointF(178, 108)])
        painter.drawPolygon(tri)
        painter.setBrush(QColor("#f8fafc"))
        painter.drawRoundedRect(QRectF(48, 178, 160, 24), 8, 8)
    finally:
        painter.end()
    return QIcon(QPixmap.fromImage(img))


def make_frame_step_icon(forward: bool) -> QIcon:
    """Crisp MPC-HC style frame-step vector icon (◀| / |▶)."""
    pm = QPixmap(16, 16)
    pm.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pm)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#dce3ec"))
        if forward:
            painter.drawRect(QRectF(3.0, 3.0, 2.0, 10.0))
            tri = QPolygonF([QPointF(7.0, 3.0), QPointF(7.0, 13.0), QPointF(13.5, 8.0)])
            painter.drawPolygon(tri)
        else:
            tri = QPolygonF([QPointF(9.0, 3.0), QPointF(9.0, 13.0), QPointF(2.5, 8.0)])
            painter.drawPolygon(tri)
            painter.drawRect(QRectF(11.0, 3.0, 2.0, 10.0))
    finally:
        painter.end()
    return QIcon(pm)


def theme_icon(name: str, fallback: QStyle.StandardPixmap) -> QIcon:
    icon = QIcon.fromTheme(name)
    if not icon.isNull():
        return icon
    style = QApplication.style()
    return style.standardIcon(fallback) if style is not None else QIcon()


def burn_subtitle_onto_image(
    img: QImage, text: str, base_font: QFont, sbs: bool = False, sbs_depth_px: int = 12
) -> QImage:
    out = img.convertToFormat(QImage.Format.Format_ARGB32_Premultiplied)
    painter = QPainter(out)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        w, h = out.width(), out.height()
        font = QFont(base_font)
        font.setPixelSize(max(18, int(round(h * (0.036 if sbs else 0.042)))))
        font.setWeight(QFont.Weight.Medium)
        painter.setFont(font)

        if sbs:
            half_w = w / 2.0
            disparity = (sbs_depth_px / 1000.0) * half_w
            regions = [(0.0, half_w, +disparity), (half_w, w - half_w, -disparity)]
        else:
            regions = [(0.0, float(w), 0.0)]
        flags = Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextWordWrap
        pad_x = max(14, int(round(h * 0.018)))
        pad_y = max(8, int(round(h * 0.01)))
        bottom_pad = max(20.0, h * 0.04)
        radius = max(6.0, h * 0.008)
        for rx, rw, shift_x in regions:
            margin_x = max(16, int(rw * 0.06))
            max_text_w = max(80, int(rw) - 2 * margin_x)
            bounds = painter.fontMetrics().boundingRect(QRect(0, 0, max_text_w, h), flags, text)
            box_w = min(rw - 16.0, bounds.width() + 2 * pad_x)
            box_h = bounds.height() + 2 * pad_y
            min_x = rx + 6.0
            max_x = rx + rw - box_w - 6.0
            raw_x = rx + (rw - box_w) / 2.0 + shift_x
            box_x = max(min_x, min(max_x, raw_x))
            box_y = max(12.0, h - box_h - bottom_pad)
            pill = QRectF(box_x, box_y, box_w, box_h)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(0, 0, 0, 188))
            painter.drawRoundedRect(pill, radius, radius)
            painter.setPen(QColor("#f5f5f5"))
            painter.drawText(pill.adjusted(pad_x, pad_y, -pad_x, -pad_y), flags, text)
    finally:
        painter.end()
    return out


def render_audio_subtitle_card(
    text: str,
    base_font: QFont,
    size: tuple[int, int] = (1920, 1080),
) -> QImage:
    """Clean metadata-free subtitle card for audio-only screenshots (no filename or timestamp)."""
    w, h = size
    img = QImage(w, h, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(QColor("#121316"))

    painter = QPainter(img)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        inset = max(24, int(round(min(w, h) * 0.03)))
        frame = QRectF(inset, inset, w - 2 * inset, h - 2 * inset)
        painter.setPen(QColor("#262932"))
        painter.setBrush(QColor("#16181d"))
        painter.drawRoundedRect(frame, 18.0, 18.0)

        pad_x = max(72, int(round(w * 0.09)))
        pad_y = max(72, int(round(h * 0.10)))
        text_box = QRect(pad_x, pad_y, w - 2 * pad_x, h - 2 * pad_y)
        flags = Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextWordWrap

        font = QFont(base_font)
        font.setWeight(QFont.Weight.Medium)
        px = max(28, int(round(h * 0.058)))
        min_px = max(20, int(round(h * 0.028)))
        while px > min_px:
            font.setPixelSize(px)
            painter.setFont(font)
            br = painter.fontMetrics().boundingRect(text_box, flags, text)
            if br.height() <= text_box.height() and br.width() <= text_box.width():
                break
            px -= 4

        painter.setFont(font)
        painter.setPen(QColor("#f3f4f6"))
        painter.drawText(text_box, flags, text)
    finally:
        painter.end()
    return img


_KWIN_LOCK = threading.Lock()


def kwin_set_keep_above(pid: int, enabled: bool) -> bool:
    with _KWIN_LOCK:
        return _kwin_set_keep_above_unlocked(pid, enabled)


def _kwin_set_keep_above_unlocked(pid: int, enabled: bool) -> bool:
    if not HAS_QT_DBUS:
        return False
    bus = QDBusConnection.sessionBus()
    if not bus.isConnected():
        return False
    iface = bus.interface()
    if iface is None or not iface.isServiceRegistered("org.kde.KWin"):
        return False

    plugin = f"srt_mpv_above_{pid}"
    unload_msg = QDBusMessage.createMethodCall(
        "org.kde.KWin", "/Scripting", "org.kde.kwin.Scripting", "unloadScript"
    )
    unload_msg.setArguments([plugin])
    bus.call(unload_msg)

    js = (
        "const wins = workspace.windowList ? workspace.windowList() : workspace.clientList();\n"
        f"for (const w of wins) {{ if (w.pid === {pid}) {{ w.keepAbove = {'true' if enabled else 'false'}; }} }}\n"
    )
    tmp_path = Path(tempfile.gettempdir()) / f"{plugin}.js"
    try:
        tmp_path.write_text(js, encoding="utf-8")
        load_msg = QDBusMessage.createMethodCall(
            "org.kde.KWin", "/Scripting", "org.kde.kwin.Scripting", "loadScript"
        )
        load_msg.setArguments([str(tmp_path.resolve()), plugin])
        reply = bus.call(load_msg)
        if reply.type() == QDBusMessage.MessageType.ErrorMessage or not reply.arguments():
            return False
        script_id = int(reply.arguments()[0])
        if script_id < 0:
            return False

        run_msg = QDBusMessage.createMethodCall(
            "org.kde.KWin", f"/Scripting/Script{script_id}", "org.kde.kwin.Script", "run"
        )
        bus.call(run_msg)
        bus.call(unload_msg)
        return True
    except Exception:
        return False
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass


def find_whisper_cli(explicit: Path | None = None) -> Path | None:
    candidates: list[Path] = []
    if explicit:
        candidates.append(explicit)
    env_cli = os.environ.get("WHISPER_CPP_CLI")
    if env_cli:
        candidates.append(Path(env_cli))
    for name in ("whisper-cli.exe", "whisper-cli") if sys.platform == "win32" else ("whisper-cli",):
        which_cli = shutil.which(name)
        if which_cli:
            candidates.append(Path(which_cli))
    candidates.extend(
        [
            Path.home() / "whisper.cpp" / "build" / "bin" / "Release" / "whisper-cli.exe",
            Path.home() / "whisper.cpp" / "build" / "bin" / "whisper-cli.exe",
            Path.home() / "whisper.cpp" / "build" / "bin" / "whisper-cli",
            Path.home() / ".local" / "bin" / "whisper-cli",
        ]
    )
    for p in candidates:
        if p.is_file() and (sys.platform == "win32" or os.access(p, os.X_OK)):
            return p.resolve()
    return None


GGML_MODEL_ALIASES: dict[str, str] = {
    "tiny": "ggml-tiny.bin",
    "tiny.en": "ggml-tiny.en.bin",
    "base": "ggml-base.bin",
    "base.en": "ggml-base.en.bin",
    "small": "ggml-small.bin",
    "small.en": "ggml-small.en.bin",
    "medium": "ggml-medium.bin",
    "medium.en": "ggml-medium.en.bin",
    "large-v3-turbo": "ggml-large-v3-turbo.bin",
    "large-v3": "ggml-large-v3.bin",
}


def ggml_target_dir(explicit_dir: Path | None = None) -> Path:
    if explicit_dir:
        return explicit_dir.expanduser()
    env_dir = os.environ.get("WHISPER_CPP_MODELS")
    if env_dir:
        return Path(env_dir).expanduser()
    wcpp_models = Path.home() / "whisper.cpp" / "models"
    if wcpp_models.is_dir():
        return wcpp_models
    return Path.home() / ".local" / "share" / "whisper.cpp" / "models"


def find_ggml_model(model_size: str, explicit: Path | None = None) -> Path | None:
    if explicit and explicit.is_file():
        return explicit.resolve()
    direct = Path(model_size).expanduser()
    if direct.is_file():
        return direct.resolve()

    filename = GGML_MODEL_ALIASES.get(model_size, model_size if model_size.endswith(".bin") else f"ggml-{model_size}.bin")
    search_dirs: list[Path] = []
    env_dir = os.environ.get("WHISPER_CPP_MODELS")
    if env_dir:
        search_dirs.append(Path(env_dir).expanduser())
    search_dirs.extend(
        [
            Path.home() / "whisper.cpp" / "models",
            Path.home() / ".local" / "share" / "whisper.cpp" / "models",
            Path.cwd() / "models",
        ]
    )
    for d in search_dirs:
        cand = d / filename
        if cand.is_file():
            return cand.resolve()
    return None


def download_ggml_model(
    model_size: str,
    dest_dir: Path | None = None,
    progress_cb=None,
    cancel_event: threading.Event | None = None,
) -> Path:
    filename = GGML_MODEL_ALIASES.get(model_size, model_size if model_size.endswith(".bin") else f"ggml-{model_size}.bin")
    target_dir = ggml_target_dir(dest_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    final_path = target_dir / filename
    tmp_path = target_dir / f".{filename}.{os.getpid()}.part"
    url = f"https://huggingface.co/ggerganov/whisper.cpp/resolve/main/{filename}"
    req = urllib.request.Request(url, headers={"User-Agent": "srt-mpv-player/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            total = int(resp.headers.get("Content-Length") or 0)
            downloaded = 0
            with open(tmp_path, "wb") as out:
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        raise RuntimeError("Model download cancelled")
                    chunk = resp.read(262144)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)
                    if progress_cb is not None:
                        progress_cb(downloaded, total)
        os.replace(tmp_path, final_path)
        return final_path.resolve()
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


class ThumbnailWorker(QThread):
    """Coalescing keyframe thumbnail extractor optimized for fast scrub-bar hover previews."""

    thumb_ready = pyqtSignal(str, int, bytes)

    def __init__(self) -> None:
        super().__init__()
        self._cond = threading.Condition()
        self._pending: tuple[str, int, float] | None = None
        self._stop = False
        self._proc_lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._ffmpeg = shutil.which("ffmpeg")

    def request(self, media_path: str, bucket_sec: int, target_sec: float) -> None:
        if not self._ffmpeg:
            return
        with self._cond:
            self._pending = (media_path, bucket_sec, target_sec)
            self._cond.notify()

    def cancel_current(self) -> None:
        with self._cond:
            self._pending = None
        with self._proc_lock:
            if self._proc and self._proc.poll() is None:
                try:
                    self._proc.kill()
                except OSError:
                    pass

    def shutdown(self) -> None:
        with self._cond:
            self._stop = True
            self._pending = None
            self._cond.notify_all()
        self.cancel_current()

    def run(self) -> None:
        if not self._ffmpeg:
            return
        while True:
            with self._cond:
                while self._pending is None and not self._stop:
                    self._cond.wait()
                if self._stop:
                    return
                req = self._pending
                self._pending = None

            assert req is not None
            media_path, bucket_sec, target_sec = req
            try:
                proc = subprocess.Popen(
                    [
                        self._ffmpeg,
                        "-v",
                        "error",
                        "-nostdin",
                        "-noaccurate_seek",
                        "-ss",
                        f"{max(0.0, target_sec):.2f}",
                        "-i",
                        media_path,
                        "-an",
                        "-sn",
                        "-dn",
                        "-frames:v",
                        "1",
                        "-vf",
                        "scale=160:-2:flags=fast_bilinear",
                        "-f",
                        "image2pipe",
                        "-vcodec",
                        "mjpeg",
                        "-q:v",
                        "8",
                        "pipe:1",
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                )
                with self._proc_lock:
                    self._proc = proc
                data, _ = proc.communicate(timeout=2.0)
                with self._proc_lock:
                    self._proc = None
                if proc.returncode == 0 and data and not self._stop:
                    self.thumb_ready.emit(media_path, bucket_sec, data)
            except Exception:
                with self._proc_lock:
                    if self._proc and self._proc.poll() is None:
                        try:
                            self._proc.kill()
                        except OSError:
                            pass
                    self._proc = None


class ScrubPreviewPopup(QFrame):
    """Frameless floating hover preview showing a fast keyframe thumbnail + timestamp/subtitle."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent, Qt.WindowType.ToolTip | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setStyleSheet(
            "QFrame { background-color: #111319; border: 1px solid #303746; border-radius: 6px; }"
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(4)

        self.img_label = QLabel()
        self.img_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.img_label.setStyleSheet("background: #090a0d; border: none; border-radius: 3px;")
        self.img_label.setVisible(False)
        layout.addWidget(self.img_label)

        self.text_label = QLabel()
        self.text_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.text_label.setWordWrap(True)
        self.text_label.setMaximumWidth(175)
        self.text_label.setStyleSheet("color: #e5e7eb; font-size: 11px; border: none;")
        layout.addWidget(self.text_label)

    def show_preview(
        self,
        global_anchor: QPoint,
        text: str,
        pixmap: QPixmap | None,
        expect_video: bool,
    ) -> None:
        self.text_label.setText(text)
        if expect_video and pixmap is not None and not pixmap.isNull():
            self.img_label.setPixmap(pixmap)
            self.img_label.setFixedSize(pixmap.size())
            self.img_label.setVisible(True)
        else:
            self.img_label.clear()
            self.img_label.setVisible(False)

        self.adjustSize()
        w, h = self.width(), self.height()
        x = global_anchor.x() - w // 2
        y = global_anchor.y() - h - 10

        screen = QApplication.screenAt(global_anchor)
        if screen is not None:
            avail = screen.availableGeometry()
            x = max(avail.left() + 6, min(avail.right() - w - 6, x))
            y = max(avail.top() + 6, y)

        self.move(x, y)
        if not self.isVisible():
            self.show()


class WaveformWorker(QThread):
    """Extracts a lightweight normalized peak envelope via ffmpeg for audio-only files."""

    peaks_ready = pyqtSignal(list)

    def __init__(self, media_path: Path, num_bins: int = 320) -> None:
        super().__init__()
        self.media_path = media_path
        self.num_bins = num_bins
        self.cancel_event = threading.Event()
        self._proc_lock = threading.Lock()
        self._proc: subprocess.Popen | None = None

    def cancel(self) -> None:
        self.cancel_event.set()
        with self._proc_lock:
            if self._proc and self._proc.poll() is None:
                try:
                    self._proc.terminate()
                except OSError:
                    pass

    def force_kill(self) -> None:
        self.cancel_event.set()
        with self._proc_lock:
            if self._proc and self._proc.poll() is None:
                try:
                    self._proc.kill()
                except OSError:
                    pass

    def run(self) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg or self.cancel_event.is_set():
            return

        try:
            proc = subprocess.Popen(
                [
                    ffmpeg,
                    "-v",
                    "error",
                    "-i",
                    str(self.media_path),
                    "-vn",
                    "-sn",
                    "-dn",
                    "-ac",
                    "1",
                    "-ar",
                    "1000",
                    "-f",
                    "s16le",
                    "pipe:1",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
            with self._proc_lock:
                self._proc = proc
                if self.cancel_event.is_set():
                    try:
                        proc.terminate()
                    except OSError:
                        pass

            buf = bytearray()
            assert proc.stdout is not None
            while not self.cancel_event.is_set():
                chunk = proc.stdout.read(65536)
                if not chunk:
                    break
                buf.extend(chunk)

            if self.cancel_event.is_set() and proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=1.0)
            with self._proc_lock:
                self._proc = None

            if self.cancel_event.is_set() or len(buf) < 4:
                return

            usable = len(buf) - (len(buf) % 2)
            samples = array.array("h")
            samples.frombytes(memoryview(buf)[:usable])
            if sys.byteorder != "little":
                samples.byteswap()

            n = len(samples)
            if n == 0:
                return

            bins = min(self.num_bins, n)
            raw_peaks: list[float] = []
            for i in range(bins):
                if self.cancel_event.is_set():
                    return
                a = (i * n) // bins
                b = max(a + 1, ((i + 1) * n) // bins)
                seg = samples[a:b]
                peak = max(abs(min(seg)), abs(max(seg)))
                raw_peaks.append(float(peak))

            ordered = sorted(raw_peaks)
            ref = ordered[min(len(ordered) - 1, int(len(ordered) * 0.98))]
            if ref <= 0.0:
                ref = max(raw_peaks) or 1.0
            norm = [min(1.0, p / ref) for p in raw_peaks]

            if not self.cancel_event.is_set():
                self.peaks_ready.emit(norm)
        except Exception:
            return


class ClickSlider(QSlider):
    """Horizontal QSlider with click-to-seek, waveform background, buffer overlay, and hover thumbnail signals."""

    hover_moved = pyqtSignal(int, QPoint)
    hover_left = pyqtSignal()

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._buffer_value: int = 0
        self._waveform_peaks: list[float] = []
        self._show_waveform: bool = True
        self._ab_a_ms: int | None = None
        self._ab_b_ms: int | None = None
        self._chapters_ms: list[tuple[int, str]] = []
        self.setMouseTracking(True)
        self.setAcceptDrops(True)
        self.setFixedHeight(18)

    def set_chapters(self, chapters: list[tuple[int, str]]) -> None:
        if chapters != self._chapters_ms:
            self._chapters_ms = list(chapters)
            self.update()

    def set_ab_loop(self, a_ms: int | None, b_ms: int | None) -> None:
        if a_ms != self._ab_a_ms or b_ms != self._ab_b_ms:
            self._ab_a_ms = a_ms
            self._ab_b_ms = b_ms
            self.update()

    def set_buffer_value(self, value: int) -> None:
        clamped = max(0, int(value))
        if clamped != self._buffer_value:
            self._buffer_value = clamped
            self.update()

    def set_waveform_peaks(self, peaks: list[float], enabled: bool) -> None:
        self._waveform_peaks = peaks
        self._show_waveform = enabled
        self.setFixedHeight(26 if (enabled and peaks) else 18)
        self.update()

    def set_show_waveform(self, enabled: bool) -> None:
        if enabled != self._show_waveform:
            self._show_waveform = enabled
            self.setFixedHeight(26 if (enabled and self._waveform_peaks) else 18)
            self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        opt = QStyleOptionSlider()
        self.initStyleOption(opt)
        groove = self.style().subControlRect(
            QStyle.ComplexControl.CC_Slider, opt, QStyle.SubControl.SC_SliderGroove, self
        )
        handle = self.style().subControlRect(
            QStyle.ComplexControl.CC_Slider, opt, QStyle.SubControl.SC_SliderHandle, self
        )
        span_val = self.maximum() - self.minimum()

        if self._show_waveform and self._waveform_peaks and groove.width() > 8:
            painter = QPainter(self)
            try:
                painter.setPen(Qt.PenStyle.NoPen)
                peaks = self._waveform_peaks
                n = len(peaks)
                gx = float(groove.x())
                gw = float(groove.width())
                cy = self.height() / 2.0
                max_half = max(3.0, (self.height() - 4.0) / 2.0)
                play_ratio = (
                    max(0.0, min(1.0, (self.value() - self.minimum()) / span_val))
                    if span_val > 0
                    else 0.0
                )
                bar_step = gw / n
                bar_w = max(1.0, bar_step - 0.8)
                played_col = QColor(59, 130, 246, 130)
                unplayed_col = QColor(148, 163, 184, 65)
                for i, amp in enumerate(peaks):
                    h_half = max(1.0, amp * max_half)
                    x = gx + i * bar_step
                    painter.setBrush(played_col if (i / n) <= play_ratio else unplayed_col)
                    painter.drawRect(QRectF(x, cy - h_half, bar_w, h_half * 2.0))
            finally:
                painter.end()

        super().paintEvent(event)

        has_ab = self._ab_a_ms is not None and span_val > 0 and groove.width() > 0
        has_ch = bool(self._chapters_ms) and span_val > 0 and groove.width() > 0
        has_buf = self._buffer_value > self.minimum() and span_val > 0 and groove.width() > 0
        if not (has_ab or has_ch or has_buf):
            return

        painter = QPainter(self)
        try:
            painter.setPen(Qt.PenStyle.NoPen)

            if has_ch:
                painter.setBrush(QColor(226, 232, 240, 170))
                tick_top = groove.top() - 1
                tick_h = groove.height() + 2
                for ch_ms, _title in self._chapters_ms:
                    if ch_ms <= 0:
                        continue
                    rc = max(0.0, min(1.0, (ch_ms - self.minimum()) / span_val))
                    xc = groove.x() + int(round(rc * groove.width()))
                    painter.drawRect(QRectF(xc - 0.75, tick_top, 1.5, tick_h))

            if has_ab:
                ra = max(0.0, min(1.0, (self._ab_a_ms - self.minimum()) / span_val))
                xa = groove.x() + int(round(ra * groove.width()))
                if self._ab_b_ms is not None and self._ab_b_ms > self._ab_a_ms:
                    rb = max(0.0, min(1.0, (self._ab_b_ms - self.minimum()) / span_val))
                    xb = groove.x() + int(round(rb * groove.width()))
                    painter.setBrush(QColor(245, 158, 11, 70))
                    painter.drawRect(QRectF(xa, groove.top() - 2, max(2, xb - xa), groove.height() + 4))
                    painter.setBrush(QColor(245, 158, 11, 235))
                    painter.drawRect(QRectF(xb - 1, groove.top() - 3, 2.0, groove.height() + 6))
                painter.setBrush(QColor(245, 158, 11, 235))
                painter.drawRect(QRectF(xa - 1, groove.top() - 3, 2.0, groove.height() + 6))

            if has_buf:
                painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                ratio = max(0.0, min(1.0, (self._buffer_value - self.minimum()) / span_val))
                buf_right = groove.x() + int(round(ratio * groove.width()))

                fill_left = max(groove.x(), handle.right() + 1)
                if buf_right > fill_left:
                    bar_h = max(3, groove.height())
                    bar_y = groove.center().y() - bar_h // 2
                    painter.setBrush(QColor(59, 130, 246, 110))
                    painter.drawRoundedRect(
                        QRectF(fill_left, bar_y, buf_right - fill_left, bar_h), 2.0, 2.0
                    )

                line_y = min(self.height() - 2, groove.bottom() + 2)
                if line_y >= 0:
                    painter.setBrush(QColor(96, 165, 250, 200))
                    painter.drawRect(QRectF(groove.x(), line_y, max(0, buf_right - groove.x()), 2.0))

                if 0.0 < ratio < 1.0 and not (handle.left() - 1 <= buf_right <= handle.right() + 1):
                    painter.setBrush(QColor(147, 197, 253, 230))
                    painter.drawRect(QRectF(buf_right - 1, groove.top() - 2, 2.0, groove.height() + 4))
        finally:
            painter.end()

    def _pos_to_value(self, event: QMouseEvent) -> int:
        opt = QStyleOptionSlider()
        self.initStyleOption(opt)
        groove = self.style().subControlRect(
            QStyle.ComplexControl.CC_Slider, opt, QStyle.SubControl.SC_SliderGroove, self
        )
        handle = self.style().subControlRect(
            QStyle.ComplexControl.CC_Slider, opt, QStyle.SubControl.SC_SliderHandle, self
        )
        span = max(1, groove.width() - handle.width())
        pos = event.position().x() - groove.x() - handle.width() / 2.0
        return QStyle.sliderValueFromPosition(self.minimum(), self.maximum(), int(round(pos)), span)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.maximum() > self.minimum():
            val = self._pos_to_value(event)
            self.setSliderDown(True)
            self.setValue(val)
            self.sliderPressed.emit()
            self.sliderMoved.emit(val)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self.maximum() > self.minimum():
            val = self._pos_to_value(event)
            anchor = self.mapToGlobal(QPoint(int(round(event.position().x())), 0))
            self.hover_moved.emit(val, anchor)
            if self.isSliderDown():
                self.setValue(val)
                self.sliderMoved.emit(val)
                event.accept()
                return
        super().mouseMoveEvent(event)

    def leaveEvent(self, event: QEvent) -> None:
        self.hover_left.emit()
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.isSliderDown():
            self.setSliderDown(False)
            self.sliderReleased.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)


class WedgeVolumeSlider(QWidget):
    """MPC-HC style wedge/triangle volume slider with direct click-and-drag."""

    valueChanged = pyqtSignal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._value: int = 80
        self._muted: bool = False
        self._dragging: bool = False
        self.setFixedSize(78, 18)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setToolTip("Volume")

    def value(self) -> int:
        return self._value

    def setValue(self, val: int) -> None:
        clamped = max(0, min(100, int(val)))
        if clamped != self._value:
            self._value = clamped
            self.update()

    def setMuted(self, muted: bool) -> None:
        if muted != self._muted:
            self._muted = muted
            self.update()

    def _x_to_val(self, x: float) -> int:
        pad = 2.0
        span = max(1.0, self.width() - 2.0 * pad)
        ratio = max(0.0, min(1.0, (x - pad) / span))
        return int(round(ratio * 100.0))

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            v = self._x_to_val(event.position().x())
            self._value = v
            self.update()
            self.valueChanged.emit(v)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging and (event.buttons() & Qt.MouseButton.LeftButton):
            v = self._x_to_val(event.position().x())
            self._value = v
            self.update()
            self.valueChanged.emit(v)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._dragging:
            self._dragging = False
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, _event: QPaintEvent) -> None:
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            pad = 2.0
            w = self.width() - 2.0 * pad
            h = float(self.height())
            base_y = h - 3.0
            top_y = 3.0

            outline = QPolygonF(
                [QPointF(pad, base_y), QPointF(pad + w, base_y), QPointF(pad + w, top_y)]
            )
            painter.setPen(QPen(QColor("#525866"), 1.0))
            painter.setBrush(QColor("#22262f"))
            painter.drawPolygon(outline)

            ratio = 0.0 if self._muted else (self._value / 100.0)
            if ratio > 0.0:
                fw = w * ratio
                fh = (base_y - top_y) * ratio
                fill = QPolygonF(
                    [
                        QPointF(pad, base_y),
                        QPointF(pad + fw, base_y),
                        QPointF(pad + fw, base_y - fh),
                    ]
                )
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor("#60a5fa"))
                painter.drawPolygon(fill)
        finally:
            painter.end()


def make_divider() -> QFrame:
    line = QFrame()
    line.setFrameShape(QFrame.Shape.VLine)
    line.setFixedWidth(1)
    line.setFixedHeight(16)
    line.setStyleSheet("background-color: #2f333d; border: none;")
    return line


class SubtitleOverlay(QWidget):
    """Transparent 2D overlay painted on top of MpvRenderView so QPainter never touches mpv's GL FBO."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setAutoFillBackground(False)

        self._has_video: bool = False
        self._subtitle: str = "Drop media or press Ctrl+O"
        self._placeholder: bool = True
        self._show_subtitles: bool = True
        self._font_px: int = 23
        self._hud_text: str = ""
        self._flash_active: bool = False
        self._waveform_peaks: list[float] = []
        self._show_waveform: bool = True
        self._progress_ratio: float = 0.0
        self._sbs_active: bool = False
        self._sbs_depth_px: int = 12
        self._hibernated_frame: QPixmap | None = None
        self._hibernated_scaled_size: QSize | None = None
        self._hibernated_scaled_pm: QPixmap | None = None
        self._stats_text: str = ""
        self.sbs_hud = SbsCanvasHud()

    def paintEvent(self, _event: QPaintEvent) -> None:
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
            rect = QRectF(self.rect())
            is_fs = self.window().isFullScreen()

            if self._hibernated_frame is not None and not self._hibernated_frame.isNull():
                painter.fillRect(rect, QColor("#000000"))
                cur_sz = self.size()
                if self._hibernated_scaled_pm is None or self._hibernated_scaled_size != cur_sz:
                    self._hibernated_scaled_pm = self._hibernated_frame.scaled(
                        cur_sz,
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                    self._hibernated_scaled_size = cur_sz
                scaled = self._hibernated_scaled_pm
                px = (self.width() - scaled.width()) // 2
                py = (self.height() - scaled.height()) // 2
                painter.drawPixmap(px, py, scaled)
            elif not self._has_video:
                painter.fillRect(rect, QColor("#161616"))
                if self._show_waveform and self._waveform_peaks:
                    peaks = self._waveform_peaks
                    n = len(peaks)
                    pad_x = 24.0
                    span_w = max(20.0, self.width() - 2.0 * pad_x)
                    cy = self.height() * 0.5
                    max_half = self.height() * 0.28
                    bar_step = span_w / n
                    bar_w = max(1.2, bar_step * 0.65)
                    played_col = QColor(59, 130, 246, 52)
                    unplayed_col = QColor(148, 163, 184, 24)
                    painter.setPen(Qt.PenStyle.NoPen)
                    for i, amp in enumerate(peaks):
                        h_half = max(1.5, amp * max_half)
                        x = pad_x + i * bar_step
                        painter.setBrush(played_col if (i / n) <= self._progress_ratio else unplayed_col)
                        painter.drawRoundedRect(QRectF(x, cy - h_half, bar_w, h_half * 2.0), 1.0, 1.0)

            if self._subtitle and (self._placeholder or self._show_subtitles):
                font = QFont(self.font())
                base_px = 16 if self._placeholder else self._font_px
                if is_fs and self._has_video and not self._placeholder:
                    base_px = int(round(base_px * 1.25))
                font.setPixelSize(base_px)
                font.setWeight(QFont.Weight.Medium)
                painter.setFont(font)

                margin_x = max(24, int(self.width() * 0.06))
                max_text_w = max(120, self.width() - 2 * margin_x)
                flags = Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextWordWrap

                if self._has_video:
                    pad_x, pad_y = (12, 7) if self._sbs_active else (18, 9)
                    bottom_pad = 38.0 if is_fs else 22.0
                    if self._sbs_active:
                        half_w = self.width() / 2.0
                        # Lift 3D subtitles above the flat 0px HUD bar so depth and occlusion never conflict
                        bottom_pad = max(bottom_pad, self.sbs_hud.bar_lift_px(half_w, float(self.height())))
                        shift = float(self._sbs_depth_px)
                        regions = [(0.0, half_w, +shift), (half_w, self.width() - half_w, -shift)]
                    else:
                        regions = [(0.0, float(self.width()), 0.0)]
                    for rx, rw, shift_x in regions:
                        rmargin = max(12, int(rw * 0.05))
                        rmax_w = max(80, int(rw) - 2 * rmargin)
                        rbounds = painter.fontMetrics().boundingRect(
                            QRect(0, 0, rmax_w, self.height()), flags, self._subtitle
                        )
                        box_w = min(rw - 12.0, rbounds.width() + 2 * pad_x)
                        box_h = rbounds.height() + 2 * pad_y
                        min_x = rx + 6.0
                        max_x = rx + rw - box_w - 6.0
                        raw_x = rx + (rw - box_w) / 2.0 + shift_x
                        box_x = max(min_x, min(max_x, raw_x))
                        box_y = max(12.0, self.height() - box_h - bottom_pad)
                        pill = QRectF(box_x, box_y, box_w, box_h)
                        painter.setPen(Qt.PenStyle.NoPen)
                        painter.setBrush(QColor(0, 0, 0, 188))
                        painter.drawRoundedRect(pill, 6.0, 6.0)
                        painter.setPen(QColor("#f5f5f5"))
                        painter.drawText(pill.adjusted(pad_x, pad_y, -pad_x, -pad_y), flags, self._subtitle)
                else:
                    text_rect = rect.adjusted(margin_x, 16, -margin_x, -16)
                    painter.setPen(QColor("#666666") if self._placeholder else QColor("#f5f5f5"))
                    painter.drawText(text_rect, flags, self._subtitle)

            if self._stats_text and not self._sbs_active:
                st_font = QFont("monospace")
                st_font.setStyleHint(QFont.StyleHint.Monospace)
                st_font.setPixelSize(11)
                painter.setFont(st_font)
                st_flags = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
                max_st_w = max(200, int(self.width() * 0.72))
                st_bounds = painter.fontMetrics().boundingRect(
                    QRect(0, 0, max_st_w, self.height()), st_flags, self._stats_text
                )
                st_rect = QRectF(
                    12.0,
                    12.0,
                    min(self.width() - 24.0, st_bounds.width() + 20.0),
                    min(self.height() - 24.0, st_bounds.height() + 16.0),
                )
                painter.setPen(QPen(QColor(148, 163, 184, 90), 1.0))
                painter.setBrush(QColor(10, 14, 20, 212))
                painter.drawRoundedRect(st_rect, 6.0, 6.0)
                painter.setPen(QColor("#e2e8f0"))
                painter.drawText(st_rect.adjusted(10.0, 8.0, -10.0, -8.0), st_flags, self._stats_text)

            if self._hud_text:
                hud_font = QFont(self.font())
                if self._sbs_active:
                    half_w = self.width() / 2.0
                    sc = SbsCanvasHud.scale_for(half_w, float(self.height()))
                    hud_font.setPixelSize(max(15, int(round(26.0 * sc))))
                    hud_font.setWeight(QFont.Weight.DemiBold)
                    painter.setFont(hud_font)
                    fm = painter.fontMetrics()
                    tw = fm.horizontalAdvance(self._hud_text)
                    th = fm.height()
                    pad_x = 20.0 * sc
                    pad_y = 11.0 * sc
                    margin = 24.0 * sc
                    radius = 10.0 * sc
                    box_w = min(half_w - 2.0 * margin, tw + 2.0 * pad_x)
                    box_h = th + 2.0 * pad_y
                    for ox in (0.0, half_w):
                        hx = ox + half_w - box_w - margin
                        hud_rect = QRectF(max(ox + margin, hx), margin, box_w, box_h)
                        painter.setPen(QPen(QColor(56, 189, 248, 175), max(1.0, 1.5 * sc)))
                        painter.setBrush(QColor(12, 15, 22, 228))
                        painter.drawRoundedRect(hud_rect, radius, radius)
                        painter.setPen(QColor("#bae6fd"))
                        painter.drawText(hud_rect, Qt.AlignmentFlag.AlignCenter, self._hud_text)
                else:
                    hud_font.setPixelSize(13)
                    hud_font.setWeight(QFont.Weight.DemiBold)
                    painter.setFont(hud_font)
                    fm = painter.fontMetrics()
                    tw = fm.horizontalAdvance(self._hud_text)
                    th = fm.height()
                    hx = self.width() - tw - 34.0
                    hy = 14.0
                    hud_rect = QRectF(max(12.0, hx), hy, min(self.width() - 24.0, tw + 22.0), th + 12.0)
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(QColor(15, 18, 24, 210))
                    painter.drawRoundedRect(hud_rect, 6.0, 6.0)
                    painter.setPen(QColor("#7cc4ff"))
                    painter.drawText(hud_rect, Qt.AlignmentFlag.AlignCenter, self._hud_text)

            if self._flash_active:
                painter.setPen(QColor(255, 255, 255, 220))
                painter.setBrush(QColor(255, 255, 255, 36))
                if self._sbs_active:
                    half_w = self.width() / 2.0
                    painter.drawRect(QRectF(2.0, 2.0, half_w - 4.0, self.height() - 4.0))
                    painter.drawRect(QRectF(half_w + 2.0, 2.0, self.width() - half_w - 4.0, self.height() - 4.0))
                else:
                    painter.drawRect(rect.adjusted(2.0, 2.0, -2.0, -2.0))

            # Dual-eye canvas HUD, menu, and mirrored software cursor (strictly clipped per eye half)
            if self._sbs_active and (self.sbs_hud.visible or self.sbs_hud.menu_open):
                half_w = self.width() / 2.0
                vh = float(self.height())
                for tx, clip_w in ((0.0, half_w), (half_w, self.width() - half_w)):
                    painter.save()
                    painter.setClipRect(QRectF(tx, 0.0, clip_w, vh))
                    painter.translate(tx, 0.0)
                    self.sbs_hud.paint_eye(painter, half_w, vh)
                    painter.restore()

            if not is_fs and not self._sbs_active and not getattr(self.window(), "_minimal_view", False):
                painter.setPen(QColor("#2a2a2a"))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRect(rect.adjusted(0.5, 0.5, -0.5, -0.5))
        finally:
            painter.end()


class MpvRenderView(QOpenGLWidget):
    """Pure OpenGL libmpv renderer with a separate transparent SubtitleOverlay child."""

    _mpv_frame_ready = pyqtSignal()
    gl_ready = pyqtSignal()
    gl_error = pyqtSignal(str)
    open_requested = pyqtSignal()
    reveal_file_requested = pyqtSignal()
    settings_requested = pyqtSignal()
    transcribe_requested = pyqtSignal()
    auto_transcribe_toggle_requested = pyqtSignal()
    cancel_queued_transcribe_requested = pyqtSignal()
    sbs_mode_selected = pyqtSignal(str)
    sbs_depth_selected = pyqtSignal(int)
    screenshot_requested = pyqtSignal()
    fullscreen_requested = pyqtSignal()
    minimal_view_toggle_requested = pyqtSignal()
    speed_step_requested = pyqtSignal(int)
    speed_set_requested = pyqtSignal(float)
    zoom_set_requested = pyqtSignal(int)
    font_step_requested = pyqtSignal(int)
    play_pause_requested = pyqtSignal()
    subtitles_toggle_requested = pyqtSignal()
    transcript_toggle_requested = pyqtSignal()
    mute_toggle_requested = pyqtSignal()
    keep_on_top_toggle_requested = pyqtSignal()
    status_bar_toggle_requested = pyqtSignal()
    burn_subs_toggle_requested = pyqtSignal()
    copy_clip_toggle_requested = pyqtSignal()
    waveform_toggle_requested = pyqtSignal()
    audio_track_selected = pyqtSignal(object)
    embedded_sub_selected = pyqtSignal(object)
    fs_pointer_moved = pyqtSignal(int, int)
    sbs_seek_requested = pyqtSignal(int)
    recent_file_selected = pyqtSignal(str)
    clear_recent_requested = pyqtSignal()
    live3d_requested = pyqtSignal()
    shader_toggled = pyqtSignal(str)
    custom_shader_toggled = pyqtSignal(str)
    custom_shader_import_requested = pyqtSignal()
    shaders_clear_requested = pyqtSignal()
    sibling_file_requested = pyqtSignal(int)
    chapter_selected = pyqtSignal(int)
    chapter_step_requested = pyqtSignal(int)
    rotate_requested = pyqtSignal(int)
    flip_toggle_requested = pyqtSignal()
    transform_reset_requested = pyqtSignal()
    loop_file_toggle_requested = pyqtSignal()
    jump_to_time_requested = pyqtSignal()
    stats_toggle_requested = pyqtSignal()
    hdr_mode_selected = pyqtSignal(str)
    hdr_tonemap_selected = pyqtSignal(str)
    hdr_peak_selected = pyqtSignal(object)
    hdr_screenshot_mode_selected = pyqtSignal(str)

    def __init__(self, player: mpv.MPV, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.mpv = player
        self.setMinimumHeight(220)
        self.setMouseTracking(True)

        self._mpv_ctx: mpv.MpvRenderContext | None = None
        self._get_proc_addr_cb = None
        self._gl_initialized: bool = False
        self._drag_origin: QPointF | None = None
        self._drag_started: bool = False
        self._last_hover_pos: QPointF | None = None
        self._last_wave_bin: int = -1

        self.overlay = SubtitleOverlay(self)
        self.overlay.setGeometry(self.rect())
        self.overlay.raise_()

        self._mpv_frame_ready.connect(self._handle_mpv_update, Qt.ConnectionType.QueuedConnection)
        self.frameSwapped.connect(self._on_frame_swapped)

        self._flash_timer = QTimer(self)
        self._flash_timer.setSingleShot(True)
        self._flash_timer.setInterval(120)
        self._flash_timer.timeout.connect(self._clear_flash)

        # 3D SBS dual-eye canvas HUD timers (60Hz cursor coalescing + auto-hide)
        self._sbs_last_painted_cursor: tuple[float, float] | None = None
        self._sbs_pending_cursor: tuple[float, float] | None = None
        self._sbs_last_hover_key: str = ""
        self._sbs_hud_consumed_press: bool = False

        self._sbs_cursor_timer = QTimer(self)
        self._sbs_cursor_timer.setSingleShot(True)
        self._sbs_cursor_timer.setInterval(16)
        self._sbs_cursor_timer.timeout.connect(self._flush_sbs_cursor)

        self._sbs_hud_hide_timer = QTimer(self)
        self._sbs_hud_hide_timer.setSingleShot(True)
        self._sbs_hud_hide_timer.setInterval(2500)
        self._sbs_hud_hide_timer.timeout.connect(self._on_sbs_hud_timeout)

        self._double_click_fullscreen: bool = False
        self._suppress_click_release: bool = False
        self._click_timer = QTimer(self)
        self._click_timer.setSingleShot(True)
        self._click_timer.timeout.connect(self._emit_deferred_play_pause)

    def _emit_deferred_play_pause(self) -> None:
        self.play_pause_requested.emit()

    def is_gl_ready(self) -> bool:
        return self._gl_initialized and self._mpv_ctx is not None

    def initializeGL(self) -> None:
        if self._mpv_ctx is not None:
            return

        def _get_proc_addr(_ctx, name: bytes) -> int:
            gl_ctx = QOpenGLContext.currentContext()
            if gl_ctx is None:
                return 0
            ptr = gl_ctx.getProcAddress(QByteArray(name))
            return int(ptr) if ptr else 0

        self._get_proc_addr_cb = mpv.MpvGlGetProcAddressFn(_get_proc_addr)
        try:
            self._mpv_ctx = mpv.MpvRenderContext(
                self.mpv,
                "opengl",
                opengl_init_params={"get_proc_address": self._get_proc_addr_cb},
            )
            self._mpv_ctx.update_cb = self._on_mpv_update
        except Exception as exc:
            self.gl_error.emit(f"libmpv OpenGL init failed: {exc}")
            return

        self._gl_initialized = True
        self.gl_ready.emit()

    def _on_mpv_update(self) -> None:
        self._mpv_frame_ready.emit()

    def _handle_mpv_update(self) -> None:
        if self._mpv_ctx is not None:
            try:
                self._mpv_ctx.update()
            except Exception:
                pass
        if not self.window().isMinimized():
            self.update()

    def _on_frame_swapped(self) -> None:
        if self._mpv_ctx is not None and hasattr(self._mpv_ctx, "report_swap"):
            try:
                self._mpv_ctx.report_swap()
            except Exception:
                pass

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self.overlay.setGeometry(self.rect())

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self.overlay.setGeometry(self.rect())
        self.overlay.raise_()

    def paintGL(self) -> None:
        if self._mpv_ctx is None:
            return
        dpr = self.devicePixelRatioF()
        w = max(1, int(round(self.width() * dpr)))
        h = max(1, int(round(self.height() * dpr)))
        self._mpv_ctx.render(
            flip_y=True,
            opengl_fbo={"w": w, "h": h, "fbo": self.defaultFramebufferObject()},
        )

    def shutdown_gl(self) -> None:
        if self._mpv_ctx is None:
            return
        self.makeCurrent()
        try:
            self._mpv_ctx.update_cb = None
            self._mpv_ctx.free()
        finally:
            self._mpv_ctx = None
            self._gl_initialized = False
            self.doneCurrent()

    def set_has_video(self, has_video: bool) -> None:
        if has_video != self.overlay._has_video:
            self.overlay._has_video = has_video
            self.overlay.update()
            self.update()

    def set_hibernated_frame(self, pm: QPixmap | None) -> None:
        self.overlay._hibernated_frame = pm
        self.overlay._hibernated_scaled_size = None
        self.overlay._hibernated_scaled_pm = None
        self.overlay.update()
        self.update()

    def set_stats_text(self, text: str) -> None:
        if text != self.overlay._stats_text:
            self.overlay._stats_text = text
            self.overlay.update()

    def has_video(self) -> bool:
        return self.overlay._has_video

    def set_waveform_peaks(self, peaks: list[float], enabled: bool) -> None:
        self.overlay._waveform_peaks = peaks
        self.overlay._show_waveform = enabled
        self._last_wave_bin = -1
        if not self.overlay._has_video:
            self.overlay.update()

    def set_show_waveform(self, enabled: bool) -> None:
        if enabled != self.overlay._show_waveform:
            self.overlay._show_waveform = enabled
            if not self.overlay._has_video:
                self.overlay.update()

    def set_progress_ratio(self, ratio: float) -> None:
        clamped = max(0.0, min(1.0, ratio))
        self.overlay._progress_ratio = clamped
        if not self.overlay._has_video and self.overlay._show_waveform and self.overlay._waveform_peaks:
            cur_bin = int(clamped * len(self.overlay._waveform_peaks))
            if cur_bin != self._last_wave_bin:
                self._last_wave_bin = cur_bin
                self.overlay.update()

    def active_subtitle(self) -> str:
        if self.overlay._placeholder or not self.overlay._show_subtitles:
            return ""
        return self.overlay._subtitle

    def trigger_flash(self) -> None:
        self.overlay._flash_active = True
        self._flash_timer.start()
        self.overlay.update()

    def _clear_flash(self) -> None:
        self.overlay._flash_active = False
        self.overlay.update()

    def set_subtitle(self, text: str, placeholder: bool = False) -> None:
        if text == self.overlay._subtitle and placeholder == self.overlay._placeholder:
            return
        self.overlay._subtitle = text
        self.overlay._placeholder = placeholder
        self.overlay.update()

    def set_show_subtitles(self, enabled: bool) -> None:
        if enabled != self.overlay._show_subtitles:
            self.overlay._show_subtitles = enabled
            self.overlay.update()

    def set_sbs_active(self, enabled: bool) -> None:
        if enabled != self.overlay._sbs_active:
            self.overlay._sbs_active = enabled
            hud = self.overlay.sbs_hud
            if enabled:
                self.setCursor(Qt.CursorShape.BlankCursor)
                hud.visible = True
                hud.menu_open = False
                hud.scrub_dragging = False
                self._sbs_hud_hide_timer.start()
            else:
                self._sbs_cursor_timer.stop()
                self._sbs_hud_hide_timer.stop()
                hud.visible = False
                hud.menu_open = False
                hud.cursor_in_view = False
                hud.scrub_dragging = False
                hud.scrub_hover_ratio = None
                hud.scrub_hover_label = ""
                self._sbs_last_painted_cursor = None
                self._sbs_pending_cursor = None
                self.unsetCursor()
            self.overlay.update()

    def is_sbs_active(self) -> bool:
        return self.overlay._sbs_active

    def is_sbs_menu_open(self) -> bool:
        return self.overlay._sbs_active and self.overlay.sbs_hud.menu_open

    def wake_sbs_hud(self) -> None:
        if not self.overlay._sbs_active:
            return
        hud = self.overlay.sbs_hud
        was_vis = hud.visible
        hud.visible = True
        self.setCursor(Qt.CursorShape.BlankCursor)
        self._sbs_hud_hide_timer.start()
        if not was_vis:
            self.overlay.update()

    def toggle_sbs_hud(self) -> None:
        if not self.overlay._sbs_active:
            return
        hud = self.overlay.sbs_hud
        if hud.visible or hud.menu_open:
            hud.visible = False
            hud.menu_open = False
            hud.scrub_hover_ratio = None
            self._sbs_hud_hide_timer.stop()
        else:
            hud.visible = True
            self._sbs_hud_hide_timer.start()
        self.overlay.update()

    def toggle_sbs_menu(self) -> None:
        if not self.overlay._sbs_active:
            return
        hud = self.overlay.sbs_hud
        hud.menu_open = not hud.menu_open
        if hud.menu_open:
            hud.visible = True
            self.setCursor(Qt.CursorShape.BlankCursor)
            self._sbs_hud_hide_timer.stop()
        else:
            self._sbs_hud_hide_timer.start()
        self.overlay.update()

    def close_sbs_menu(self) -> bool:
        if not self.overlay._sbs_active or not self.overlay.sbs_hud.menu_open:
            return False
        self.overlay.sbs_hud.menu_open = False
        self._sbs_hud_hide_timer.start()
        self.overlay.update()
        return True

    def update_sbs_hud_state(
        self,
        *,
        pos_ms: int | None = None,
        duration_ms: int | None = None,
        paused: bool | None = None,
        rate: float | None = None,
        show_subs: bool | None = None,
        font_px: int | None = None,
        sbs_mode: str | None = None,
        sbs_depth_px: int | None = None,
        is_fullscreen: bool | None = None,
    ) -> None:
        hud = self.overlay.sbs_hud
        changed = False
        for attr, val in (
            ("pos_ms", pos_ms),
            ("duration_ms", duration_ms),
            ("paused", paused),
            ("rate", rate),
            ("show_subs", show_subs),
            ("font_px", font_px),
            ("sbs_mode", sbs_mode),
            ("sbs_depth_px", sbs_depth_px),
            ("is_fullscreen", is_fullscreen),
        ):
            if val is not None and getattr(hud, attr) != val:
                setattr(hud, attr, val)
                changed = True
        if changed and self.overlay._sbs_active and (hud.visible or hud.menu_open):
            self.overlay.update()

    def _on_sbs_hud_timeout(self) -> None:
        if not self.overlay._sbs_active:
            return
        hud = self.overlay.sbs_hud
        half_w = self.width() * 0.5
        if hud.menu_open or hud.scrub_dragging or (hud.cursor_in_view and hud.is_hovering_ui(half_w, float(self.height()))):
            self._sbs_hud_hide_timer.start()
            return
        hud.visible = False
        hud.cursor_in_view = False
        hud.scrub_hover_ratio = None
        hud.scrub_hover_label = ""
        self._sbs_last_painted_cursor = None
        self.overlay.update()

    def _flush_sbs_cursor(self) -> None:
        if not self.overlay._sbs_active or self._sbs_pending_cursor is None:
            return
        hud = self.overlay.sbs_hud
        old_pos = self._sbs_last_painted_cursor
        ex, ey = self._sbs_pending_cursor
        self._sbs_pending_cursor = None
        hud.eye_x = ex
        hud.eye_y = ey
        hud.cursor_in_view = True

        half_w = self.width() * 0.5
        vh = float(self.height())
        hit = hud.hit_test(ex, ey, half_w, vh)
        hover_key = f"{hit[0]}:{hit[1]}" if hit else ""
        hover_changed = hover_key != self._sbs_last_hover_key
        self._sbs_last_hover_key = hover_key

        # Update scrub hover preview pill (replaces single-eye ScrubPreviewPopup)
        win = self.window()
        prev_scrub_lbl = hud.scrub_hover_label
        if hit and hit[0] == "scrub" and hud.duration_ms > 0:
            ratio = float(hit[1])
            hud.scrub_hover_ratio = ratio
            ms = int(round(ratio * hud.duration_ms))
            hud.scrub_hover_label = win._hover_preview_for_ms(ms) if hasattr(win, "_hover_preview_for_ms") else fmt_time(ms)
        elif not hud.scrub_dragging:
            hud.scrub_hover_ratio = None
            hud.scrub_hover_label = ""
        scrub_changed = hud.scrub_hover_label != prev_scrub_lbl

        self._sbs_last_painted_cursor = (ex, ey)
        if hover_changed or scrub_changed or hud.scrub_dragging:
            self.overlay.update()
        else:
            reg = SbsCanvasHud.cursor_dirty_region(old_pos, (ex, ey), self.width(), self.height())
            if not reg.isEmpty():
                self.overlay.update(reg)

    def _dispatch_sbs_action(self, action: str, payload: object) -> None:
        if action == "play_pause":
            self.play_pause_requested.emit()
        elif action == "speed_cycle":
            self.speed_step_requested.emit(1)
        elif action == "set_speed":
            self.speed_set_requested.emit(float(payload))
        elif action == "toggle_subs":
            self.subtitles_toggle_requested.emit()
        elif action == "font_step":
            self.font_step_requested.emit(int(payload))
        elif action == "set_sbs_mode":
            mode = str(payload)
            if mode == "off":
                self.overlay.sbs_hud.menu_open = False
            self.sbs_mode_selected.emit(mode)
        elif action == "set_sbs_depth":
            self.sbs_depth_selected.emit(int(payload))
        elif action == "toggle_menu":
            self.toggle_sbs_menu()
        elif action == "close_menu":
            self.close_sbs_menu()
        elif action == "toggle_fullscreen":
            self.fullscreen_requested.emit()

    def leaveEvent(self, event: QEvent) -> None:
        if self.overlay._sbs_active:
            hud = self.overlay.sbs_hud
            hud.cursor_in_view = False
            hud.scrub_hover_ratio = None
            hud.scrub_hover_label = ""
            self._sbs_pending_cursor = None
            self._sbs_last_painted_cursor = None
            self.overlay.update()
        super().leaveEvent(event)

    def set_sbs_depth_px(self, px: int) -> None:
        clamped = max(-48, min(48, int(px)))
        if clamped != self.overlay._sbs_depth_px:
            self.overlay._sbs_depth_px = clamped
            self.overlay.update()

    def set_hud_text(self, text: str) -> None:
        if text != self.overlay._hud_text:
            self.overlay._hud_text = text
            self.overlay.update()

    def set_font_px(self, px: int) -> None:
        self.overlay._font_px = px
        self.overlay.update()

    def refresh_overlay(self) -> None:
        self.overlay.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self.window().setFocus()
        if self.overlay._sbs_active and event.button() == Qt.MouseButton.LeftButton:
            hud = self.overlay.sbs_hud
            ex, ey = SbsCanvasHud.map_pointer(event.position().x(), event.position().y(), self.width(), self.height())
            hud.eye_x, hud.eye_y = ex, ey
            hud.cursor_in_view = True
            self.wake_sbs_hud()
            hit = hud.hit_test(ex, ey, self.width() * 0.5, float(self.height()))
            if hit is not None:
                self._sbs_hud_consumed_press = True
                self._drag_origin = None
                self._drag_started = False
                action, payload = hit
                if action == "scrub" and hud.duration_ms > 0:
                    hud.scrub_dragging = True
                    ratio = float(payload)
                    ms = int(round(ratio * hud.duration_ms))
                    hud.pos_ms = ms
                    hud.scrub_hover_ratio = ratio
                    self.sbs_seek_requested.emit(ms)
                    self.overlay.update()
                elif action not in ("bar_bg", "menu_bg"):
                    self._dispatch_sbs_action(action, payload)
                event.accept()
                return
            if hud.menu_open:
                # Clicking outside the open dual-eye menu dismisses it without toggling play/pause
                self._sbs_hud_consumed_press = True
                self._drag_origin = None
                self._drag_started = False
                self.close_sbs_menu()
                event.accept()
                return
            self._sbs_hud_consumed_press = False

        if event.button() == Qt.MouseButton.MiddleButton:
            self.screenshot_requested.emit()
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_origin = event.position()
            self._drag_started = False
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            if self._double_click_fullscreen and not (self.overlay._sbs_active and self._sbs_hud_consumed_press):
                self._click_timer.stop()
                self._suppress_click_release = True
                self._drag_origin = None
                self._drag_started = False
                self.fullscreen_requested.emit()
                event.accept()
                return
            self._drag_origin = event.position()
            self._drag_started = False
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        win = self.window()
        if self.overlay._sbs_active:
            hud = self.overlay.sbs_hud
            ex, ey = SbsCanvasHud.map_pointer(event.position().x(), event.position().y(), self.width(), self.height())
            if hud.scrub_dragging and (event.buttons() & Qt.MouseButton.LeftButton) and hud.duration_ms > 0:
                ratio = hud.scrub_ratio_for_x(ex, self.width() * 0.5, float(self.height()))
                ms = int(round(ratio * hud.duration_ms))
                hud.eye_x, hud.eye_y = ex, ey
                hud.pos_ms = ms
                hud.scrub_hover_ratio = ratio
                hud.scrub_hover_label = (
                    win._hover_preview_for_ms(ms) if hasattr(win, "_hover_preview_for_ms") else fmt_time(ms)
                )
                self.sbs_seek_requested.emit(ms)
                self.overlay.update()
                event.accept()
                return
            self.wake_sbs_hud()
            self._sbs_pending_cursor = (ex, ey)
            if not self._sbs_cursor_timer.isActive():
                self._sbs_cursor_timer.start()

        if (
            self._drag_origin is not None
            and not self._drag_started
            and (event.buttons() & Qt.MouseButton.LeftButton)
            and not win.isFullScreen()
            and not (self.overlay._sbs_active and self.overlay.sbs_hud.scrub_dragging)
        ):
            delta = event.position() - self._drag_origin
            if delta.manhattanLength() >= QApplication.startDragDistance():
                self._drag_started = True
                self._drag_origin = None
                handle = win.windowHandle()
                if handle is not None and handle.startSystemMove():
                    event.accept()
                    return

        if not self.overlay._sbs_active and (win.isFullScreen() or getattr(win, "_minimal_view", False)):
            pos = event.position()
            if self._last_hover_pos is None or (pos - self._last_hover_pos).manhattanLength() >= 4.0:
                self._last_hover_pos = pos
                self.fs_pointer_moved.emit(int(pos.y()), self.height())

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self.overlay._sbs_active and event.button() == Qt.MouseButton.LeftButton:
            hud = self.overlay.sbs_hud
            if hud.scrub_dragging:
                hud.scrub_dragging = False
                self._sbs_hud_consumed_press = False
                self._sbs_hud_hide_timer.start()
                self.overlay.update()
                event.accept()
                return
            if self._sbs_hud_consumed_press:
                self._sbs_hud_consumed_press = False
                self._drag_origin = None
                self._drag_started = False
                event.accept()
                return

        if self._suppress_click_release and event.button() == Qt.MouseButton.LeftButton:
            self._suppress_click_release = False
            self._drag_origin = None
            self._drag_started = False
            event.accept()
            return

        was_click = (
            event.button() == Qt.MouseButton.LeftButton
            and not self._drag_started
            and self._drag_origin is not None
            and (event.position() - self._drag_origin).manhattanLength() < QApplication.startDragDistance()
        )
        self._drag_origin = None
        self._drag_started = False
        if was_click:
            if self._double_click_fullscreen:
                interval = max(120, min(260, QApplication.doubleClickInterval()))
                self._click_timer.start(interval)
            else:
                self.play_pause_requested.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def contextMenuEvent(self, event: QContextMenuEvent) -> None:
        if self.overlay._sbs_active:
            ex, ey = SbsCanvasHud.map_pointer(event.pos().x(), event.pos().y(), self.width(), self.height())
            self.overlay.sbs_hud.eye_x, self.overlay.sbs_hud.eye_y = ex, ey
            self.overlay.sbs_hud.cursor_in_view = True
            self.toggle_sbs_menu()
            event.accept()
            return
        win = self.window()
        menu = QMenu(self)
        menu.setStyleSheet(
            "QMenu { min-width: 175px; padding: 4px 0px; }"
            "QMenu::item { padding: 5px 30px 5px 14px; }"
            "QMenu::right-arrow { margin-right: 6px; }"
        )

        # File submenu
        file_menu = menu.addMenu("File")
        act_open = file_menu.addAction("Open File... (Ctrl+O)")
        reveal_key = win._hotkey_label("reveal_file") if hasattr(win, "_hotkey_label") else "L"
        act_reveal = file_menu.addAction(f"Open File Location ({reveal_key})")
        act_reveal.setEnabled(getattr(win, "current_media", None) is not None)
        act_live3d = file_menu.addAction("Open in Live 3D (2D→3D)")
        act_live3d.setEnabled(self.has_video() and getattr(win, "current_media", None) is not None)
        recent_actions: dict = {}
        act_clear_recent = None
        recent_limit = int(getattr(win, "_recent_files_limit", 10))
        if recent_limit > 0:
            file_menu.addSeparator()
            recent_menu = file_menu.addMenu("Open Recent")
            recent_list = list(getattr(win, "_recent_files", []))[:recent_limit]
            if recent_list:
                for p_str in recent_list:
                    p = Path(p_str)
                    act_rec = recent_menu.addAction(p.name or p_str)
                    act_rec.setToolTip(p_str)
                    recent_actions[act_rec] = p_str
                recent_menu.addSeparator()
                act_clear_recent = recent_menu.addAction("Clear Recent")
            else:
                act_empty = recent_menu.addAction("No recent files")
                act_empty.setEnabled(False)
        menu.addSeparator()

        # View submenu
        view_menu = menu.addMenu("View")
        act_fs = view_menu.addAction("Exit Fullscreen (F)" if win.isFullScreen() else "Fullscreen (F)")
        act_minimal = view_menu.addAction("Minimal View (Hide UI)")
        act_minimal.setCheckable(True)
        act_minimal.setChecked(bool(getattr(win, "_minimal_view", False)))
        act_top = view_menu.addAction("Keep on Top While Playing (K)")
        act_top.setCheckable(True)
        act_top.setChecked(bool(getattr(win, "_keep_on_top_playing", True)))
        view_menu.addSeparator()
        act_trans = view_menu.addAction("Toggle Transcript Sidebar (T)")
        act_trans.setCheckable(True)
        act_trans.setChecked(bool(getattr(win, "_pre_fs_sidebar", False)))
        act_status_bar = view_menu.addAction("Show Status Bar")
        act_status_bar.setCheckable(True)
        act_status_bar.setChecked(bool(getattr(win, "_show_status_bar", True)))
        stats_key = win._hotkey_label("toggle_stats") if hasattr(win, "_hotkey_label") else "I"
        act_stats = view_menu.addAction(f"Media Stats Overlay ({stats_key})")
        act_stats.setCheckable(True)
        act_stats.setChecked(bool(getattr(win, "_show_stats_overlay", False)))
        act_wave = view_menu.addAction("Audio Waveform Background")
        act_wave.setCheckable(True)
        act_wave.setChecked(bool(getattr(win, "_show_waveform", True)))
        view_menu.addSeparator()
        zoom_menu = view_menu.addMenu("Video Zoom")
        zoom_menu.setEnabled(self.has_video())
        zoom_preset_actions: dict = {}
        cur_zoom = int(getattr(win, "_video_zoom_pct", 100))
        for pct in VIDEO_ZOOM_PRESETS:
            act_z = zoom_menu.addAction(f"{pct}%")
            act_z.setCheckable(True)
            act_z.setChecked(cur_zoom == pct)
            zoom_preset_actions[act_z] = pct
        transform_menu = view_menu.addMenu("Transform")
        transform_menu.setEnabled(self.has_video())
        rot_key = win._hotkey_label("rotate_cw") if hasattr(win, "_hotkey_label") else "R"
        act_rot_cw = transform_menu.addAction(f"Rotate 90° CW ({rot_key})")
        act_rot_ccw = transform_menu.addAction("Rotate 90° CCW")
        act_flip_h = transform_menu.addAction("Flip Horizontal")
        act_flip_h.setCheckable(True)
        act_flip_h.setChecked(bool(getattr(win, "_video_hflip", False)))
        transform_menu.addSeparator()
        act_reset_transform = transform_menu.addAction("Reset Transform")
        active_shaders = set(getattr(win, "_active_shaders", set()))
        custom_shaders = list(getattr(win, "_custom_shaders", []))
        active_custom_shaders = set(getattr(win, "_active_custom_shaders", set()))
        total_active_shaders = len(active_shaders) + len(active_custom_shaders)
        shader_menu_title = (
            f"Video Shaders ({total_active_shaders} active)" if total_active_shaders else "Video Shaders"
        )
        shaders_menu = view_menu.addMenu(shader_menu_title)
        shaders_menu.setEnabled(self.has_video())
        shader_actions: dict = {}
        custom_shader_actions: dict = {}
        for preset in (p for p in SHADER_PRESETS if p.category == "enhance"):
            act_sh = shaders_menu.addAction(preset.label)
            act_sh.setCheckable(True)
            act_sh.setChecked(preset.id in active_shaders)
            act_sh.setToolTip(preset.description)
            shader_actions[act_sh] = preset.id
        shaders_menu.addSeparator()
        for preset in (p for p in SHADER_PRESETS if p.category == "scale"):
            act_sh = shaders_menu.addAction(preset.label)
            act_sh.setCheckable(True)
            act_sh.setChecked(preset.id in active_shaders)
            act_sh.setToolTip(preset.description)
            shader_actions[act_sh] = preset.id
        if custom_shaders:
            shaders_menu.addSeparator()
            for c_path in custom_shaders:
                act_csh = shaders_menu.addAction(f"Custom: {Path(c_path).name}")
                act_csh.setCheckable(True)
                act_csh.setChecked(c_path in active_custom_shaders)
                act_csh.setToolTip(c_path)
                custom_shader_actions[act_csh] = c_path
        shaders_menu.addSeparator()
        act_import_shader = shaders_menu.addAction("Import Custom .glsl Shader...")
        act_clear_shaders = shaders_menu.addAction("Clear All Shaders")
        act_clear_shaders.setEnabled(total_active_shaders > 0)

        hdr_badge = str(getattr(win, "_hdr_badge", ""))
        hdr_title = f"HDR & Tone Mapping ({hdr_badge})" if hdr_badge else "HDR & Tone Mapping"
        hdr_menu = view_menu.addMenu(hdr_title)
        hdr_menu.setEnabled(self.has_video())
        cur_hdr_mode = str(getattr(win, "_hdr_mode", "auto"))
        hdr_mode_actions: dict = {}
        for h_code, h_label in HDR_MODES:
            act_hm = hdr_menu.addAction(h_label)
            act_hm.setCheckable(True)
            act_hm.setChecked(cur_hdr_mode == h_code)
            hdr_mode_actions[act_hm] = h_code
        tm_menu = hdr_menu.addMenu("Tone-Mapping Curve")
        cur_tm = str(getattr(win, "_hdr_tone_mapping", "bt.2390"))
        hdr_tm_actions: dict = {}
        for tm_code, tm_label in TONE_MAPPING_CURVES:
            act_tm = tm_menu.addAction(tm_label)
            act_tm.setCheckable(True)
            act_tm.setChecked(cur_tm == tm_code)
            hdr_tm_actions[act_tm] = tm_code
        peak_menu = hdr_menu.addMenu("Target Peak Brightness")
        cur_peak = getattr(win, "_hdr_target_peak", "auto")
        hdr_peak_actions: dict = {}
        for pk_val, pk_label in TARGET_PEAK_PRESETS:
            act_pk = peak_menu.addAction(pk_label)
            act_pk.setCheckable(True)
            act_pk.setChecked(str(cur_peak) == str(pk_val))
            hdr_peak_actions[act_pk] = pk_val

        # Playback submenu
        playback_menu = menu.addMenu("Playback")
        prev_f_key = win._hotkey_label("prev_file") if hasattr(win, "_hotkey_label") else "PgUp"
        next_f_key = win._hotkey_label("next_file") if hasattr(win, "_hotkey_label") else "PgDown"
        act_prev_file = playback_menu.addAction(f"Previous File in Folder ({prev_f_key})")
        act_next_file = playback_menu.addAction(f"Next File in Folder ({next_f_key})")
        has_media = getattr(win, "current_media", None) is not None
        act_prev_file.setEnabled(has_media)
        act_next_file.setEnabled(has_media)
        jump_key = win._hotkey_label("jump_to_time") if hasattr(win, "_hotkey_label") else "Ctrl+G"
        act_jump_time = playback_menu.addAction(f"Jump to Time... ({jump_key})")
        act_jump_time.setEnabled(has_media)
        loop_key = win._hotkey_label("toggle_loop") if hasattr(win, "_hotkey_label") else "Ctrl+L"
        act_loop_file = playback_menu.addAction(f"Loop Current File ({loop_key})")
        act_loop_file.setCheckable(True)
        act_loop_file.setChecked(bool(getattr(win, "_loop_file", False)))
        playback_menu.addSeparator()
        chapters = list(getattr(win, "_chapters", []))
        chapter_actions: dict = {}
        act_prev_chap = None
        act_next_chap = None
        if chapters:
            chap_menu = playback_menu.addMenu(f"Chapters ({len(chapters)})")
            pc_key = win._hotkey_label("prev_chapter") if hasattr(win, "_hotkey_label") else "Shift+Left"
            nc_key = win._hotkey_label("next_chapter") if hasattr(win, "_hotkey_label") else "Shift+Right"
            act_prev_chap = chap_menu.addAction(f"Previous Chapter ({pc_key})")
            act_next_chap = chap_menu.addAction(f"Next Chapter ({nc_key})")
            chap_menu.addSeparator()
            cur_pos_ms = win.current_pos_ms() if hasattr(win, "current_pos_ms") else 0
            cur_chap_idx = 0
            for ci, (cms, _) in enumerate(chapters):
                if cur_pos_ms >= cms:
                    cur_chap_idx = ci
            for ci, (cms, ctitle) in enumerate(chapters):
                act_c = chap_menu.addAction(f"{fmt_time(cms)}  {ctitle}")
                act_c.setCheckable(True)
                act_c.setChecked(ci == cur_chap_idx)
                chapter_actions[act_c] = ci
        speed_menu = playback_menu.addMenu("Speed")
        up_key = win._hotkey_label("speed_up") if hasattr(win, "_hotkey_label") else "]"
        dn_key = win._hotkey_label("speed_down") if hasattr(win, "_hotkey_label") else "["
        act_speed_up = speed_menu.addAction(f"Increase Speed ({up_key})")
        act_speed_down = speed_menu.addAction(f"Decrease Speed ({dn_key})")
        speed_menu.addSeparator()
        speed_preset_actions: dict = {}
        cur_rate = float(getattr(win, "_playback_rate", 1.0))
        for r in PLAYBACK_RATES:
            act_r = speed_menu.addAction(f"{r:g}x")
            act_r.setCheckable(True)
            act_r.setChecked(abs(cur_rate - r) < 1e-3)
            speed_preset_actions[act_r] = r

        audio_actions: dict = {}
        sub_actions: dict = {}
        try:
            tracks = self.mpv.track_list or []
        except Exception:
            tracks = []

        audio_tracks = [t for t in tracks if t.get("type") == "audio"]
        sub_tracks = [t for t in tracks if t.get("type") == "sub"]

        if audio_tracks:
            audio_menu = playback_menu.addMenu("Audio Track")
            any_audio_sel = any(t.get("selected") for t in audio_tracks)
            act_no_aud = audio_menu.addAction("Disable Audio")
            act_no_aud.setCheckable(True)
            act_no_aud.setChecked(not any_audio_sel)
            audio_actions[act_no_aud] = "no"
            for t in audio_tracks:
                parts = [f"#{t['id']}"]
                if t.get("lang"):
                    parts.append(str(t["lang"]))
                if t.get("title"):
                    parts.append(str(t["title"]))
                if t.get("codec"):
                    parts.append(f"({t['codec']})")
                act = audio_menu.addAction(" ".join(parts))
                act.setCheckable(True)
                act.setChecked(bool(t.get("selected")))
                audio_actions[act] = int(t["id"])

        # Subtitles submenu
        subs_menu = menu.addMenu("Subtitles")
        act_subs = subs_menu.addAction("Hide Subtitles (V)" if self.overlay._show_subtitles else "Show Subtitles (V)")
        font_menu = subs_menu.addMenu("Font Size")
        up_k = win._hotkey_label("font_up") if hasattr(win, "_hotkey_label") else "="
        dn_k = win._hotkey_label("font_down") if hasattr(win, "_hotkey_label") else "-"
        cur_px = int(getattr(win, "_sub_font_px", 23))
        act_font_up = font_menu.addAction(f"Increase Font Size ({up_k})")
        act_font_dn = font_menu.addAction(f"Decrease Font Size ({dn_k})")
        font_menu.addSeparator()
        act_font_cur = font_menu.addAction(f"Current: {cur_px} px")
        act_font_cur.setEnabled(False)
        if sub_tracks:
            sub_menu = subs_menu.addMenu("Embedded Subtitles")
            any_sub_sel = any(t.get("selected") for t in sub_tracks)
            act_no_sub = sub_menu.addAction("None (Use SRT / Whisper Overlay)")
            act_no_sub.setCheckable(True)
            act_no_sub.setChecked(not any_sub_sel)
            sub_actions[act_no_sub] = "no"
            for t in sub_tracks:
                parts = [f"#{t['id']}"]
                if t.get("lang"):
                    parts.append(str(t["lang"]))
                if t.get("title"):
                    parts.append(str(t["title"]))
                if t.get("codec"):
                    parts.append(f"({t['codec']})")
                act = sub_menu.addAction(" ".join(parts))
                act.setCheckable(True)
                act.setChecked(bool(t.get("selected")))
                sub_actions[act] = int(t["id"])
        sbs_menu = subs_menu.addMenu("3D SBS Subtitles")
        sbs_actions: dict = {}
        cur_sbs = str(getattr(win, "_sbs_mode", "auto"))
        for code, label in SBS_MODES:
            act_sbs = sbs_menu.addAction(label)
            act_sbs.setCheckable(True)
            act_sbs.setChecked(cur_sbs == code)
            sbs_actions[act_sbs] = code
        sbs_menu.addSeparator()
        sbs_depth_actions: dict = {}
        cur_depth = int(getattr(win, "_sbs_depth_px", 12))
        for label, px_val in (("Flat (0px)", 0), ("Subtle Pop-Out (8px)", 8), ("Medium Pop-Out (16px)", 16), ("Strong Pop-Out (24px)", 24), ("Recessed (-12px)", -12)):
            act_d = sbs_menu.addAction(label)
            act_d.setCheckable(True)
            act_d.setChecked(cur_depth == px_val)
            sbs_depth_actions[act_d] = px_val
        subs_menu.addSeparator()
        act_retrans = subs_menu.addAction("Re-transcribe with Whisper")
        act_retrans.setEnabled(getattr(win, "current_media", None) is not None)
        act_cancel_queue = None
        if getattr(win, "_queued_transcribe_media", None) is not None:
            act_cancel_queue = subs_menu.addAction("Cancel Queued Transcription")

        # Screenshot submenu
        shot_menu = menu.addMenu("Screenshot")
        shot_key = win._hotkey_label("screenshot") if hasattr(win, "_hotkey_label") else "S"
        shot_label = f"Save Screenshot ({shot_key})" if self.has_video() else f"Save Subtitle Screenshot ({shot_key})"
        act_shot = shot_menu.addAction(shot_label)
        act_shot.setEnabled(self.has_video() or bool(self.active_subtitle()))
        shot_menu.addSeparator()
        act_burn = shot_menu.addAction("Burn Subtitles into Video Screenshots")
        act_burn.setCheckable(True)
        act_burn.setChecked(bool(getattr(win, "_burn_subs_screenshot", True)))
        act_clip = shot_menu.addAction("Copy Screenshots to Clipboard")
        act_clip.setCheckable(True)
        act_clip.setChecked(bool(getattr(win, "_copy_screenshot_clipboard", True)))
        hdr_shot_menu = shot_menu.addMenu("HDR Screenshots")
        cur_hdr_shot = str(getattr(win, "_hdr_screenshot_mode", "tone_mapped"))
        hdr_shot_actions: dict = {}
        for hs_code, hs_label in HDR_SCREENSHOT_MODES:
            act_hs = hdr_shot_menu.addAction(hs_label)
            act_hs.setCheckable(True)
            act_hs.setChecked(cur_hdr_shot == hs_code)
            hdr_shot_actions[act_hs] = hs_code

        menu.addSeparator()
        cfg_key = win._hotkey_label("open_settings") if hasattr(win, "_hotkey_label") else "Ctrl+,"
        act_settings = menu.addAction(f"Settings... ({cfg_key})")

        chosen = menu.exec(event.globalPos())
        if chosen is act_open:
            self.open_requested.emit()
        elif chosen is act_reveal:
            self.reveal_file_requested.emit()
        elif chosen is act_live3d:
            self.live3d_requested.emit()
        elif chosen in recent_actions:
            self.recent_file_selected.emit(recent_actions[chosen])
        elif act_clear_recent is not None and chosen is act_clear_recent:
            self.clear_recent_requested.emit()
        elif chosen is act_fs:
            self.fullscreen_requested.emit()
        elif chosen is act_minimal:
            self.minimal_view_toggle_requested.emit()
        elif chosen is act_speed_up:
            self.speed_step_requested.emit(1)
        elif chosen is act_speed_down:
            self.speed_step_requested.emit(-1)
        elif chosen in speed_preset_actions:
            self.speed_set_requested.emit(speed_preset_actions[chosen])
        elif chosen in zoom_preset_actions:
            self.zoom_set_requested.emit(zoom_preset_actions[chosen])
        elif chosen is act_subs:
            self.subtitles_toggle_requested.emit()
        elif chosen is act_font_up:
            self.font_step_requested.emit(2)
        elif chosen is act_font_dn:
            self.font_step_requested.emit(-2)
        elif chosen is act_trans:
            self.transcript_toggle_requested.emit()
        elif chosen is act_status_bar:
            self.status_bar_toggle_requested.emit()
        elif chosen is act_stats:
            self.stats_toggle_requested.emit()
        elif chosen is act_rot_cw:
            self.rotate_requested.emit(90)
        elif chosen is act_rot_ccw:
            self.rotate_requested.emit(-90)
        elif chosen is act_flip_h:
            self.flip_toggle_requested.emit()
        elif chosen is act_reset_transform:
            self.transform_reset_requested.emit()
        elif chosen is act_prev_file:
            self.sibling_file_requested.emit(-1)
        elif chosen is act_next_file:
            self.sibling_file_requested.emit(1)
        elif chosen is act_jump_time:
            self.jump_to_time_requested.emit()
        elif chosen is act_loop_file:
            self.loop_file_toggle_requested.emit()
        elif act_prev_chap is not None and chosen is act_prev_chap:
            self.chapter_step_requested.emit(-1)
        elif act_next_chap is not None and chosen is act_next_chap:
            self.chapter_step_requested.emit(1)
        elif chosen in chapter_actions:
            self.chapter_selected.emit(chapter_actions[chosen])
        elif chosen is act_retrans:
            self.transcribe_requested.emit()
        elif act_cancel_queue is not None and chosen is act_cancel_queue:
            self.cancel_queued_transcribe_requested.emit()
        elif chosen in sbs_actions:
            self.sbs_mode_selected.emit(sbs_actions[chosen])
        elif chosen in sbs_depth_actions:
            self.sbs_depth_selected.emit(sbs_depth_actions[chosen])
        elif chosen is act_top:
            self.keep_on_top_toggle_requested.emit()
        elif chosen is act_wave:
            self.waveform_toggle_requested.emit()
        elif chosen in shader_actions:
            self.shader_toggled.emit(shader_actions[chosen])
        elif chosen in custom_shader_actions:
            self.custom_shader_toggled.emit(custom_shader_actions[chosen])
        elif chosen is act_import_shader:
            self.custom_shader_import_requested.emit()
        elif chosen is act_clear_shaders:
            self.shaders_clear_requested.emit()
        elif chosen in hdr_mode_actions:
            self.hdr_mode_selected.emit(hdr_mode_actions[chosen])
        elif chosen in hdr_tm_actions:
            self.hdr_tonemap_selected.emit(hdr_tm_actions[chosen])
        elif chosen in hdr_peak_actions:
            self.hdr_peak_selected.emit(hdr_peak_actions[chosen])
        elif chosen in hdr_shot_actions:
            self.hdr_screenshot_mode_selected.emit(hdr_shot_actions[chosen])
        elif chosen is act_burn:
            self.burn_subs_toggle_requested.emit()
        elif chosen is act_clip:
            self.copy_clip_toggle_requested.emit()
        elif chosen in audio_actions:
            self.audio_track_selected.emit(audio_actions[chosen])
        elif chosen in sub_actions:
            self.embedded_sub_selected.emit(sub_actions[chosen])
        elif chosen is act_shot:
            self.screenshot_requested.emit()
        elif chosen is act_settings:
            self.settings_requested.emit()
        event.accept()

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        self.window().dragEnterEvent(event)

    def dragMoveEvent(self, event: QDragMoveEvent) -> None:
        self.window().dragMoveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        self.window().dropEvent(event)


if HAS_QT_DBUS:

    @pyqtClassInfo("D-Bus Interface", "org.mpris.MediaPlayer2")
    class MprisRootAdaptor(QDBusAbstractAdaptor):
        def __init__(self, parent: QObject, window: "SrtMpvPlayer") -> None:
            super().__init__(parent)
            self._win = window

        @pyqtProperty(bool)
        def CanQuit(self) -> bool:
            return True

        @pyqtProperty(bool)
        def CanRaise(self) -> bool:
            return True

        @pyqtProperty(bool)
        def HasTrackList(self) -> bool:
            return False

        @pyqtProperty(str)
        def Identity(self) -> str:
            return "SRT MPV Player"

        @pyqtProperty(str)
        def DesktopEntry(self) -> str:
            return "srt-mpv-player"

        @pyqtProperty("QStringList")
        def SupportedUriSchemes(self) -> list[str]:
            return ["file"]

        @pyqtProperty("QStringList")
        def SupportedMimeTypes(self) -> list[str]:
            return [
                "audio/mpeg",
                "audio/flac",
                "audio/ogg",
                "audio/opus",
                "audio/wav",
                "audio/mp4",
                "audio/aac",
                "video/mp4",
                "video/x-matroska",
                "video/webm",
                "video/quicktime",
                "video/x-msvideo",
                "video/mpeg",
                "video/mp2t",
            ]

        @pyqtSlot()
        def Raise(self) -> None:
            self._win.showNormal()
            self._win.raise_()
            self._win.activateWindow()

        @pyqtSlot()
        def Quit(self) -> None:
            self._win.close()

    @pyqtClassInfo("D-Bus Interface", "org.mpris.MediaPlayer2.Player")
    class MprisPlayerAdaptor(QDBusAbstractAdaptor):
        Seeked = pyqtSignal("qlonglong")

        def __init__(self, parent: QObject, window: "SrtMpvPlayer") -> None:
            super().__init__(parent)
            self._win = window

        @pyqtProperty(str)
        def PlaybackStatus(self) -> str:
            return self._win.mpris_playback_status()

        @pyqtProperty(float)
        def Rate(self) -> float:
            return self._win._playback_rate

        @Rate.setter
        def Rate(self, value: float) -> None:
            self._win.set_playback_rate(value)

        @pyqtProperty(float)
        def MinimumRate(self) -> float:
            return PLAYBACK_RATES[0]

        @pyqtProperty(float)
        def MaximumRate(self) -> float:
            return PLAYBACK_RATES[-1]

        @pyqtProperty("QVariantMap")
        def Metadata(self) -> dict:
            return self._win.mpris_metadata()

        @pyqtProperty(float)
        def Volume(self) -> float:
            return 0.0 if self._win._muted else self._win._volume

        @Volume.setter
        def Volume(self, value: float) -> None:
            self._win.set_volume(value)

        @pyqtProperty("qlonglong")
        def Position(self) -> int:
            return int(self._win.current_pos_ms()) * 1000

        @pyqtProperty(bool)
        def CanGoNext(self) -> bool:
            return bool(self._win.cues)

        @pyqtProperty(bool)
        def CanGoPrevious(self) -> bool:
            return bool(self._win.cues)

        @pyqtProperty(bool)
        def CanPlay(self) -> bool:
            return self._win.current_media is not None

        @pyqtProperty(bool)
        def CanPause(self) -> bool:
            return self._win.current_media is not None

        @pyqtProperty(bool)
        def CanSeek(self) -> bool:
            return self._win._duration_ms > 0

        @pyqtProperty(bool)
        def CanControl(self) -> bool:
            return True

        @pyqtSlot()
        def Next(self) -> None:
            self._win.jump_cue(1)

        @pyqtSlot()
        def Previous(self) -> None:
            self._win.jump_cue(-1)

        @pyqtSlot()
        def Pause(self) -> None:
            self._win.set_paused(True)

        @pyqtSlot()
        def PlayPause(self) -> None:
            self._win.toggle_play()

        @pyqtSlot()
        def Stop(self) -> None:
            self._win.stop_playback()

        @pyqtSlot()
        def Play(self) -> None:
            self._win.set_paused(False)

        @pyqtSlot("qlonglong")
        def Seek(self, offset_us: int) -> None:
            self._win.seek_relative(int(offset_us // 1000))

        @pyqtSlot(QDBusObjectPath, "qlonglong")
        def SetPosition(self, track_id: QDBusObjectPath, pos_us: int) -> None:
            if track_id.path() == self._win.current_track_id():
                self._win.seek_to(int(pos_us // 1000))

        @pyqtSlot(str)
        def OpenUri(self, uri: str) -> None:
            url = QUrl(uri)
            if url.isLocalFile():
                self._win.load_media(Path(url.toLocalFile()))

    class MprisBridge(QObject):
        _path_registered: bool = False

        def __init__(self, window: "SrtMpvPlayer") -> None:
            super().__init__(window)
            self._win = window
            self._bus = QDBusConnection.sessionBus()
            self._service_name: str | None = None
            self.root_adaptor: MprisRootAdaptor | None = None
            self.player_adaptor: MprisPlayerAdaptor | None = None

            if MprisBridge._path_registered or not self._bus.isConnected():
                return

            self.root_adaptor = MprisRootAdaptor(self, window)
            self.player_adaptor = MprisPlayerAdaptor(self, window)

            if not self._bus.registerObject(
                MPRIS_PATH,
                self,
                QDBusConnection.RegisterOption.ExportAdaptors,
            ):
                return
            MprisBridge._path_registered = True

            if self._bus.registerService(MPRIS_SERVICE):
                self._service_name = MPRIS_SERVICE
            else:
                inst = f"{MPRIS_SERVICE}.instance{os.getpid()}"
                if self._bus.registerService(inst):
                    self._service_name = inst
                else:
                    self._bus.unregisterObject(MPRIS_PATH)
                    MprisBridge._path_registered = False

        def emit_properties(self, changed: dict) -> None:
            if not self._service_name or not changed:
                return
            empty_str_array = QDBusArgument()
            empty_str_array.beginArray(QMetaType(QMetaType.Type.QString.value))
            empty_str_array.endArray()

            msg = QDBusMessage.createSignal(
                MPRIS_PATH,
                "org.freedesktop.DBus.Properties",
                "PropertiesChanged",
            )
            msg.setArguments(["org.mpris.MediaPlayer2.Player", changed, empty_str_array])
            self._bus.send(msg)

        def emit_seeked(self, pos_ms: int) -> None:
            if self._service_name and self.player_adaptor:
                self.player_adaptor.Seeked.emit(int(pos_ms) * 1000)

        def close(self) -> None:
            if self._service_name:
                self._bus.unregisterObject(MPRIS_PATH)
                self._bus.unregisterService(self._service_name)
                self._service_name = None
                MprisBridge._path_registered = False


class BaseWhisperWorker(QThread):
    cue_ready = pyqtSignal(object)
    backend_info = pyqtSignal(str)
    util_update = pyqtSignal(str)
    status_update = pyqtSignal(str)
    done = pyqtSignal(int, str)
    failed = pyqtSignal(str)

    def __init__(self) -> None:
        super().__init__()
        self.cancel_event = threading.Event()

    def cancel(self) -> None:
        self.cancel_event.set()

    def force_kill(self) -> None:
        self.cancel()


class WhisperCppWorker(BaseWhisperWorker):
    def __init__(
        self,
        media_path: Path,
        cli_path: Path,
        model_path: Path,
        device_pref: str,
        language: str = "auto",
        srt_mode: str = "same_or_fallback",
        embed_mode: str = "embed_suffix",
        fallback_dir: Path | None = None,
    ) -> None:
        super().__init__()
        self.media_path = media_path
        self.cli_path = cli_path
        self.model_path = model_path
        self.model_size = model_path.stem.removeprefix("ggml-") if model_path else "small"
        self.download_missing_model = False
        self.device_pref = device_pref
        self.language = language or "auto"
        self.srt_mode = srt_mode
        self.embed_mode = embed_mode
        self.fallback_dir = fallback_dir
        self._proc_lock = threading.Lock()
        self._proc: subprocess.Popen | None = None

    def cancel(self) -> None:
        super().cancel()
        with self._proc_lock:
            if self._proc and self._proc.poll() is None:
                try:
                    self._proc.terminate()
                except OSError:
                    pass

    def force_kill(self) -> None:
        super().cancel()
        with self._proc_lock:
            if self._proc and self._proc.poll() is None:
                try:
                    self._proc.kill()
                except OSError:
                    pass

    def _set_proc(self, proc: subprocess.Popen | None) -> None:
        with self._proc_lock:
            self._proc = proc
            if proc is not None and self.cancel_event.is_set():
                try:
                    proc.terminate()
                except OSError:
                    pass

    def run(self) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            self.failed.emit("ffmpeg not found in PATH (required to extract 16 kHz audio)")
            return

        if self.model_path is None or not self.model_path.is_file():
            if not self.download_missing_model:
                self.failed.emit(f"GGML model '{self.model_size}' not found")
                return
            self.status_update.emit(f"Downloading ggml-{self.model_size}.bin...")
            last_pct = -1
            def _on_dl(done: int, total: int) -> None:
                nonlocal last_pct
                if total > 0:
                    pct = int(done * 100 / total)
                    if pct != last_pct:
                        last_pct = pct
                        self.status_update.emit(f"Downloading ggml-{self.model_size}.bin... {pct}%")
                else:
                    self.status_update.emit(f"Downloading ggml-{self.model_size}.bin... {done // (1024 * 1024)} MB")
            try:
                self.model_path = download_ggml_model(
                    self.model_size,
                    progress_cb=_on_dl,
                    cancel_event=self.cancel_event,
                )
            except Exception as exc:
                if not self.cancel_event.is_set():
                    self.failed.emit(f"Model download failed: {exc}")
                return

        try:
            with tempfile.TemporaryDirectory(prefix="srt_wcpp_") as tmpdir:
                wav_path = Path(tmpdir) / "audio.wav"
                self.status_update.emit("Extracting 16 kHz audio...")
                ff_proc = subprocess.Popen(
                    [
                        ffmpeg,
                        "-v",
                        "error",
                        "-y",
                        "-i",
                        str(self.media_path),
                        "-vn",
                        "-sn",
                        "-dn",
                        "-ar",
                        "16000",
                        "-ac",
                        "1",
                        "-c:a",
                        "pcm_s16le",
                        str(wav_path),
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                self._set_proc(ff_proc)
                _, ff_err = ff_proc.communicate()
                self._set_proc(None)

                if self.cancel_event.is_set():
                    return
                if ff_proc.returncode != 0:
                    self.failed.emit(f"ffmpeg failed: {ff_err.strip() or ff_proc.returncode}")
                    return

                cmd: list[str] = []
                stdbuf = shutil.which("stdbuf")
                if stdbuf:
                    cmd.extend([stdbuf, "-oL"])
                cmd.extend(
                    [
                        str(self.cli_path),
                        "-m",
                        str(self.model_path),
                        "-f",
                        str(wav_path),
                        "-l",
                        self.language,
                    ]
                )
                if self.device_pref == "cpu":
                    cmd.append("-ng")
                else:
                    threads = max(1, min(4, (os.cpu_count() or 4) // 2))
                    cmd.extend(["-t", str(threads)])

                init_mode = "CPU" if self.device_pref == "cpu" else "GPU"
                self.backend_info.emit(f"whisper.cpp ({init_mode})")
                self.status_update.emit(f"Starting whisper.cpp ({self.model_path.name})...")

                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                )
                self._set_proc(proc)

                stderr_tail: deque[str] = deque(maxlen=30)
                state = {
                    "backend": "CPU" if self.device_pref == "cpu" else "",
                    "device": "",
                    "vendor": "cpu" if self.device_pref == "cpu" else "auto",
                    "await_dev_family": "",
                }
                state_lock = threading.Lock()
                stop_monitor = threading.Event()

                def _update_backend_label() -> None:
                    b = state["backend"]
                    d = state["device"]
                    if b and d:
                        self.backend_info.emit(f"{b}: {d}")
                    elif b:
                        self.backend_info.emit(f"whisper.cpp ({b})")

                def _drain_stderr() -> None:
                    assert proc.stderr is not None
                    for line in proc.stderr:
                        clean = line.rstrip()
                        stderr_tail.append(clean)
                        if self.cancel_event.is_set():
                            continue
                        with state_lock:
                            m_vk = VULKAN_DEV_RE.search(clean)
                            if m_vk and not state["device"]:
                                dev = m_vk.group(1).strip()
                                state["backend"] = "Vulkan"
                                state["device"] = dev
                                state["vendor"] = infer_gpu_vendor(dev)
                                _update_backend_label()
                                continue

                            m_ch = CUDA_HIP_INIT_RE.search(clean)
                            if m_ch:
                                fam = m_ch.group(1).upper()
                                state["await_dev_family"] = "ROCm" if fam == "ROCM" else "CUDA"
                                state["backend"] = state["await_dev_family"]
                                state["vendor"] = "amd" if state["backend"] == "ROCm" else "nvidia"
                                _update_backend_label()
                                continue

                            if SYCL_INIT_RE.search(clean):
                                state["await_dev_family"] = "SYCL"
                                state["backend"] = "SYCL"
                                state["vendor"] = "intel"
                                _update_backend_label()
                                continue

                            m_d0 = DEVICE0_RE.match(clean)
                            if m_d0 and not state["device"]:
                                dev = m_d0.group(1).strip()
                                state["device"] = dev
                                if not state["backend"]:
                                    state["backend"] = state["await_dev_family"] or "GPU"
                                state["vendor"] = infer_gpu_vendor(dev)
                                _update_backend_label()
                                continue

                            if state["await_dev_family"] == "SYCL" and not state["device"]:
                                m_st = SYCL_TABLE_DEV_RE.match(clean)
                                if m_st and "name" not in m_st.group(1).lower():
                                    dev = m_st.group(1).strip()
                                    state["device"] = dev
                                    state["vendor"] = infer_gpu_vendor(dev)
                                    _update_backend_label()
                                    continue

                            m_bg = BACKEND_GPU_RE.search(clean)
                            if m_bg:
                                raw_b = re.sub(r"\d+$", "", m_bg.group(1))
                                if raw_b and not state["backend"]:
                                    state["backend"] = raw_b
                                    state["vendor"] = infer_gpu_vendor(raw_b)
                                    _update_backend_label()
                                continue

                            if "use gpu = 0" in clean.lower() and not state["device"]:
                                state["backend"] = "CPU"
                                state["vendor"] = "cpu"
                                _update_backend_label()

                def _poll_util() -> None:
                    mon = ResourceMonitor()
                    while not stop_monitor.is_set() and not self.cancel_event.is_set():
                        if proc.poll() is not None:
                            break
                        with state_lock:
                            vendor = state["vendor"]
                        txt = mon.sample(vendor, proc.pid)
                        if txt and not self.cancel_event.is_set():
                            self.util_update.emit(txt)
                        stop_monitor.wait(1.0)
                    if not self.cancel_event.is_set():
                        self.util_update.emit("")

                err_thread = threading.Thread(target=_drain_stderr, daemon=True)
                mon_thread = threading.Thread(target=_poll_util, daemon=True)
                err_thread.start()
                mon_thread.start()

                collected: list[Cue] = []
                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    if self.cancel_event.is_set():
                        break
                    m = WCPP_LINE_RE.match(raw_line.strip())
                    if not m:
                        continue
                    start_ms = _to_ms(*m.groups()[:4])
                    end_ms = _to_ms(*m.groups()[4:8])
                    text = m.group(9).strip()
                    if not text:
                        continue
                    cue = Cue(start_ms, end_ms, text)
                    collected.append(cue)
                    self.cue_ready.emit(cue)

                if self.cancel_event.is_set() and proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=0.5)
                    except subprocess.TimeoutExpired:
                        proc.kill()

                rc = proc.wait()
                stop_monitor.set()
                err_thread.join(timeout=0.5)
                mon_thread.join(timeout=0.5)
                self._set_proc(None)

                if self.cancel_event.is_set():
                    return
                if rc != 0:
                    err_msg = " | ".join(list(stderr_tail)[-3:]) or f"exit code {rc}"
                    self.failed.emit(f"whisper-cli failed: {err_msg}")
                    return

                if not collected:
                    self.status_update.emit("No speech detected (SRT not written)")
                    return

                if self.srt_mode == "none":
                    self.done.emit(len(collected), "memory only (auto-export off)")
                    return
                try:
                    out_srt, embedded = export_subtitles_and_embed(
                        self.media_path,
                        collected,
                        srt_mode=self.srt_mode,
                        embed_mode=self.embed_mode,
                        fallback_dir=self.fallback_dir,
                    )
                    label = f"{out_srt.name} + {embedded.name}" if (out_srt and embedded) else (out_srt.name if out_srt else "memory only")
                    self.done.emit(len(collected), label)
                except Exception as exc:
                    self.failed.emit(f"Could not export SRT: {exc}")
        except Exception as exc:
            if not self.cancel_event.is_set():
                self.failed.emit(str(exc))


class FasterWhisperWorker(BaseWhisperWorker):
    def __init__(
        self,
        media_path: Path,
        model_size: str,
        device_pref: str,
        model_cache: dict,
        model_lock: threading.Lock,
        language: str = "auto",
        srt_mode: str = "same_or_fallback",
        embed_mode: str = "embed_suffix",
        fallback_dir: Path | None = None,
    ) -> None:
        super().__init__()
        self.media_path = media_path
        self.model_size = model_size
        self.device_pref = device_pref
        self.model_cache = model_cache
        self.model_lock = model_lock
        self.language = language or "auto"
        self.srt_mode = srt_mode
        self.embed_mode = embed_mode
        self.fallback_dir = fallback_dir

    def _get_model(self):
        key = (self.model_size, self.device_pref)
        if key in self.model_cache:
            return self.model_cache[key]

        import ctranslate2
        from faster_whisper import WhisperModel

        want_gpu = self.device_pref in ("cuda", "rocm") or (
            self.device_pref == "auto" and ctranslate2.get_cuda_device_count() > 0
        )

        if want_gpu:
            os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
            label = "ROCm" if self.device_pref == "rocm" else "CUDA"
            try:
                self.status_update.emit(f"Loading faster-whisper '{self.model_size}' on {label} (float16)...")
                model = WhisperModel(self.model_size, device="cuda", compute_type="float16")
                vendor = "amd" if label == "ROCm" else "nvidia"
                self.model_cache[key] = (model, f"faster-whisper ({label})", vendor)
                return self.model_cache[key]
            except Exception as exc:
                self.status_update.emit(f"GPU init failed ({exc}); falling back to CPU (int8)...")

        self.status_update.emit(f"Loading faster-whisper '{self.model_size}' on CPU (int8)...")
        model = WhisperModel(self.model_size, device="cpu", compute_type="int8")
        self.model_cache[key] = (model, "faster-whisper (CPU)", "cpu")
        return self.model_cache[key]

    def run(self) -> None:
        stop_monitor = threading.Event()
        try:
            with self.model_lock:
                if self.cancel_event.is_set():
                    return

                model, label, vendor = self._get_model()
                if self.cancel_event.is_set():
                    return
                self.backend_info.emit(label)

                def _poll_util() -> None:
                    mon = ResourceMonitor()
                    while not stop_monitor.is_set() and not self.cancel_event.is_set():
                        txt = mon.sample(vendor, os.getpid())
                        if txt and not self.cancel_event.is_set():
                            self.util_update.emit(txt)
                        stop_monitor.wait(1.0)
                    if not self.cancel_event.is_set():
                        self.util_update.emit("")

                mon_thread = threading.Thread(target=_poll_util, daemon=True)
                mon_thread.start()

                self.status_update.emit("Transcribing via faster-whisper...")
                lang_arg = None if self.language == "auto" else self.language
                segments, _ = model.transcribe(
                    str(self.media_path),
                    beam_size=5,
                    vad_filter=True,
                    language=lang_arg,
                )

                collected: list[Cue] = []
                for seg in segments:
                    if self.cancel_event.is_set():
                        return
                    text = seg.text.strip()
                    if not text:
                        continue
                    cue = Cue(int(seg.start * 1000), int(seg.end * 1000), text)
                    collected.append(cue)
                    self.cue_ready.emit(cue)

                stop_monitor.set()
                mon_thread.join(timeout=0.5)

                if self.cancel_event.is_set():
                    return

                if not collected:
                    self.status_update.emit("No speech detected (SRT not written)")
                    return

                if self.srt_mode == "none":
                    self.done.emit(len(collected), "memory only (auto-export off)")
                    return
                try:
                    out_srt, embedded = export_subtitles_and_embed(
                        self.media_path,
                        collected,
                        srt_mode=self.srt_mode,
                        embed_mode=self.embed_mode,
                        fallback_dir=self.fallback_dir,
                    )
                    out_label = f"{out_srt.name} + {embedded.name}" if (out_srt and embedded) else (out_srt.name if out_srt else "memory only")
                    self.done.emit(len(collected), out_label)
                except Exception as exc:
                    self.failed.emit(f"Could not export SRT: {exc}")
        except Exception as exc:
            if not self.cancel_event.is_set():
                self.failed.emit(str(exc))
        finally:
            stop_monitor.set()


class SettingsDialog(QDialog):
    """Tabbed preferences dialog for playback, export/directories, Whisper, and hotkeys."""

    settings_applied = pyqtSignal(dict)

    def __init__(self, cfg: dict, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Settings — SRT MPV Player")
        self.setWindowIcon(load_app_icon())
        self.resize(660, 650)
        self.setMinimumSize(560, 580)

        self._hotkey_edits: dict[str, QKeySequenceEdit] = {}
        self._build_ui(cfg)
        self._check_hotkey_conflicts()

    def _browse_dir(self, target: QLineEdit, title: str) -> None:
        start = str(Path(target.text().strip() or str(Path.home())).expanduser())
        chosen = QFileDialog.getExistingDirectory(self, title, start)
        if chosen:
            target.setText(chosen)

    def _browse_file(self, target: QLineEdit, title: str, flt: str) -> None:
        start = str(Path(target.text().strip()).expanduser().parent) if target.text().strip() else str(Path.home())
        chosen, _ = QFileDialog.getOpenFileName(self, title, start, flt)
        if chosen:
            target.setText(chosen)

    def _make_path_row(self, value: str, placeholder: str, browse_cb) -> tuple[QWidget, QLineEdit]:
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(6)
        edit = QLineEdit(value)
        edit.setPlaceholderText(placeholder)
        edit.setClearButtonEnabled(True)
        btn = QPushButton("Browse...")
        btn.setFixedWidth(84)
        btn.clicked.connect(lambda: browse_cb(edit))
        h.addWidget(edit, stretch=1)
        h.addWidget(btn)
        return row, edit

    def _build_ui(self, cfg: dict) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        self.tabs = QTabWidget()
        root.addWidget(self.tabs, stretch=1)

        # --- Tab 1: General & Playback ---
        tab_gen = QWidget()
        gen_v = QVBoxLayout(tab_gen)
        gen_v.setContentsMargins(12, 12, 12, 12)
        gen_v.setSpacing(12)

        grp_play = QGroupBox("Playback && Display")
        form_play = QFormLayout(grp_play)
        form_play.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        form_play.setSpacing(8)

        self.hwdec_combo = QComboBox()
        self.hwdec_combo.setEditable(True)
        for m in ("auto-copy", "d3d11va-copy", "nvdec-copy", "dxva2-copy", "vaapi-copy", "vaapi", "vulkan-copy", "no"):
            self.hwdec_combo.addItem(m)
        self.hwdec_combo.setCurrentText(str(cfg["hwdec"]))
        form_play.addRow("Hardware decoding (mpv):", self.hwdec_combo)

        self.seek_step_spin = QSpinBox()
        self.seek_step_spin.setRange(1, 60)
        self.seek_step_spin.setSuffix(" s")
        self.seek_step_spin.setValue(int(cfg["seek_step_sec"]))
        form_play.addRow("Seek step (Left / Right):", self.seek_step_spin)

        self.offset_step_spin = QSpinBox()
        self.offset_step_spin.setRange(10, 1000)
        self.offset_step_spin.setSingleStep(25)
        self.offset_step_spin.setSuffix(" ms")
        self.offset_step_spin.setValue(int(cfg["offset_step_ms"]))
        form_play.addRow("Subtitle offset step:", self.offset_step_spin)

        self.font_px_spin = QSpinBox()
        self.font_px_spin.setRange(14, 48)
        self.font_px_spin.setSuffix(" px")
        self.font_px_spin.setValue(int(cfg["sub_font_px"]))
        form_play.addRow("Subtitle font size:", self.font_px_spin)

        self.audio_shot_combo = QComboBox()
        self.audio_shot_combo.setEditable(True)
        for res in ("1920x1080", "2560x1440", "1280x720", "1080x1080"):
            self.audio_shot_combo.addItem(res)
        self.audio_shot_combo.setCurrentText(str(cfg["audio_shot_size"]))
        form_play.addRow("Audio screenshot size:", self.audio_shot_combo)

        self.sbs_mode_combo = QComboBox()
        for code, label in SBS_MODES:
            self.sbs_mode_combo.addItem(label, code)
        idx_sbs = self.sbs_mode_combo.findData(cfg.get("sbs_mode", "auto"))
        self.sbs_mode_combo.setCurrentIndex(max(0, idx_sbs))
        form_play.addRow("3D SBS subtitles:", self.sbs_mode_combo)

        self.sbs_depth_spin = QSpinBox()
        self.sbs_depth_spin.setRange(-48, 48)
        self.sbs_depth_spin.setSuffix(" px")
        self.sbs_depth_spin.setToolTip("Positive = raised toward viewer (negative parallax); negative = recessed")
        self.sbs_depth_spin.setValue(int(cfg.get("sbs_depth_px", 12)))
        form_play.addRow("3D SBS depth shift:", self.sbs_depth_spin)
        self.recent_files_spin = QSpinBox()
        self.recent_files_spin.setRange(0, 20)
        self.recent_files_spin.setSpecialValueText("Disabled (0)")
        self.recent_files_spin.setSuffix(" files")
        self.recent_files_spin.setToolTip("Number of recently opened media files to remember in File → Open Recent (0 hides it)")
        self.recent_files_spin.setValue(max(0, min(20, int(cfg.get("recent_files_limit", 10)))))
        form_play.addRow("Recent files history:", self.recent_files_spin)
        gen_v.addWidget(grp_play)

        grp_beh = QGroupBox("Behavior && Privacy")
        beh_v = QVBoxLayout(grp_beh)
        beh_v.setSpacing(6)
        self.chk_fit_window = QCheckBox("Fit window to video aspect ratio (on open && resize)")
        self.chk_fit_window.setChecked(bool(cfg.get("fit_window_to_video", True)))
        self.chk_reuse_instance = QCheckBox("Reuse existing window when opening files from file manager")
        self.chk_reuse_instance.setChecked(bool(cfg.get("reuse_existing_instance", False)))
        self.chk_resume_playback = QCheckBox("Remember playback position (resume where you left off)")
        self.chk_resume_playback.setChecked(bool(cfg.get("resume_playback", True)))
        self.chk_dblclick_fs = QCheckBox("Double-click video to toggle fullscreen")
        self.chk_dblclick_fs.setChecked(bool(cfg.get("double_click_fullscreen", False)))
        self.chk_keep_top = QCheckBox("Keep window on top while playing")
        self.chk_keep_top.setChecked(bool(cfg["keep_on_top_playing"]))
        self.chk_waveform = QCheckBox("Show audio waveform background (audio-only files)")
        self.chk_waveform.setChecked(bool(cfg["show_waveform"]))
        self.chk_burn_subs = QCheckBox("Burn active subtitles into video screenshots")
        self.chk_burn_subs.setChecked(bool(cfg["burn_subs_screenshot"]))
        self.chk_copy_clip = QCheckBox("Copy screenshots directly to clipboard")
        self.chk_copy_clip.setChecked(bool(cfg["copy_screenshot_clipboard"]))
        self.chk_strip_meta = QCheckBox("Strip ancillary PNG metadata chunks from screenshots")
        self.chk_strip_meta.setChecked(bool(cfg["strip_png_metadata"]))
        self.chk_invert_scrub = QCheckBox("Invert two-finger trackpad scrubbing direction")
        self.chk_invert_scrub.setChecked(bool(cfg["invert_scrub_gesture"]))
        self.chk_invert_vol = QCheckBox("Invert two-finger trackpad volume direction")
        self.chk_invert_vol.setChecked(bool(cfg["invert_volume_gesture"]))
        for chk in (
            self.chk_fit_window,
            self.chk_reuse_instance,
            self.chk_resume_playback,
            self.chk_dblclick_fs,
            self.chk_keep_top,
            self.chk_waveform,
            self.chk_burn_subs,
            self.chk_copy_clip,
            self.chk_strip_meta,
            self.chk_invert_scrub,
            self.chk_invert_vol,
        ):
            beh_v.addWidget(chk)
        gen_v.addWidget(grp_beh)
        gen_v.addStretch(1)
        self.tabs.addTab(tab_gen, "General")

        # --- Tab 2: Export & Directories ---
        tab_exp = QWidget()
        exp_v = QVBoxLayout(tab_exp)
        exp_v.setContentsMargins(12, 12, 12, 12)
        exp_v.setSpacing(12)

        grp_dirs = QGroupBox("Directories")
        form_dirs = QFormLayout(grp_dirs)
        form_dirs.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        form_dirs.setSpacing(8)

        shot_row, self.screenshots_dir_edit = self._make_path_row(
            str(cfg["screenshots_dir"]),
            str(Path.home() / "Pictures" / "Screenshots"),
            lambda e: self._browse_dir(e, "Select Screenshots Directory"),
        )
        form_dirs.addRow("Screenshots folder:", shot_row)

        sub_row, self.subtitled_dir_edit = self._make_path_row(
            str(cfg["subtitled_dir"]),
            str(Path.home() / "Videos" / "Subtitled"),
            lambda e: self._browse_dir(e, "Select Subtitled Fallback Directory"),
        )
        form_dirs.addRow("Subtitled fallback folder:", sub_row)
        exp_v.addWidget(grp_dirs)

        grp_exp = QGroupBox("Subtitle Export && Embedding")
        form_exp = QFormLayout(grp_exp)
        form_exp.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        form_exp.setSpacing(8)

        self.srt_mode_combo = QComboBox()
        for code, label in SRT_EXPORT_MODES:
            self.srt_mode_combo.addItem(label, code)
        idx_srt = self.srt_mode_combo.findData(cfg["srt_export_mode"])
        self.srt_mode_combo.setCurrentIndex(max(0, idx_srt))
        form_exp.addRow("SRT auto-export:", self.srt_mode_combo)

        self.embed_mode_combo = QComboBox()
        for code, label in VIDEO_EMBED_MODES:
            self.embed_mode_combo.addItem(label, code)
        idx_emb = self.embed_mode_combo.findData(cfg["video_embed_mode"])
        self.embed_mode_combo.setCurrentIndex(max(0, idx_emb))
        form_exp.addRow("Video embedding:", self.embed_mode_combo)

        self.chk_auto_reembed = QCheckBox("Auto-remux video into _subtitled copy after editing embedded subtitles")
        self.chk_auto_reembed.setChecked(bool(cfg["auto_reembed_edits"]))
        form_exp.addRow("", self.chk_auto_reembed)

        hint = QLabel("Originals are never overwritten; embedded copies always use the '_subtitled' suffix.")
        hint.setStyleSheet("color: #8e96a4; font-size: 11px;")
        hint.setWordWrap(True)
        form_exp.addRow("", hint)
        exp_v.addWidget(grp_exp)
        exp_v.addStretch(1)
        self.tabs.addTab(tab_exp, "Export && Paths")

        # --- Tab 3: Whisper ---
        tab_wh = QWidget()
        wh_v = QVBoxLayout(tab_wh)
        wh_v.setContentsMargins(12, 12, 12, 12)
        wh_v.setSpacing(12)

        grp_eng = QGroupBox("Transcription Engine")
        form_eng = QFormLayout(grp_eng)
        form_eng.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        form_eng.setSpacing(8)

        self.backend_combo = QComboBox()
        for b in ("auto", "whisper-cpp"):
            self.backend_combo.addItem(b)
        self.backend_combo.setCurrentText(str(cfg["backend"]))
        form_eng.addRow("Backend:", self.backend_combo)

        self.device_combo = QComboBox()
        for d in ("auto", "vulkan", "cuda", "rocm", "sycl", "cpu"):
            self.device_combo.addItem(d)
        self.device_combo.setCurrentText(str(cfg["device"]))
        form_eng.addRow("Accelerator device:", self.device_combo)

        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        for m in ("tiny", "base", "small", "medium", "large-v3-turbo", "large-v3"):
            self.model_combo.addItem(m)
        self.model_combo.setCurrentText(str(cfg["model_size"]))
        form_eng.addRow("Model:", self.model_combo)

        self.lang_combo = QComboBox()
        self.lang_combo.setEditable(True)
        for lang in ("auto", "en", "es", "fr", "de", "it", "pt", "ja", "ko", "zh"):
            self.lang_combo.addItem(lang)
        self.lang_combo.setCurrentText(str(cfg["whisper_lang"]))
        form_eng.addRow("Language:", self.lang_combo)
        self.chk_auto_transcribe = QCheckBox("Automatically start transcription when no .srt exists")
        self.chk_auto_transcribe.setChecked(bool(cfg.get("auto_transcribe", True)))
        form_eng.addRow("", self.chk_auto_transcribe)
        wh_v.addWidget(grp_eng)

        grp_ov = QGroupBox("Custom Paths (Optional)")
        form_ov = QFormLayout(grp_ov)
        form_ov.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        form_ov.setSpacing(8)

        cli_row, self.whisper_cli_edit = self._make_path_row(
            str(cfg["whisper_cli"] or ""),
            "Auto-detect (~/whisper.cpp/build/bin/whisper-cli)",
            lambda e: self._browse_file(e, "Select whisper-cli Binary", "All Files (*)"),
        )
        form_ov.addRow("whisper-cli binary:", cli_row)

        mod_row, self.whisper_model_edit = self._make_path_row(
            str(cfg["whisper_model"] or ""),
            "Auto-detect (~/whisper.cpp/models/ggml-<model>.bin)",
            lambda e: self._browse_file(e, "Select GGML Model File", "GGML Models (*.bin);;All Files (*)"),
        )
        form_ov.addRow("GGML model file:", mod_row)
        wh_v.addWidget(grp_ov)
        wh_v.addStretch(1)
        self.tabs.addTab(tab_wh, "Whisper")

        # --- Tab 4: Hotkeys ---
        tab_hk = QWidget()
        hk_v = QVBoxLayout(tab_hk)
        hk_v.setContentsMargins(12, 12, 12, 12)
        hk_v.setSpacing(8)

        self.hk_filter = QLineEdit()
        self.hk_filter.setPlaceholderText("Filter actions or shortcuts...")
        self.hk_filter.setClearButtonEnabled(True)
        self.hk_filter.textChanged.connect(self._filter_hotkeys)
        hk_v.addWidget(self.hk_filter)

        self.hk_table = QTableWidget(len(HOTKEY_LABELS), 3)
        self.hk_table.setHorizontalHeaderLabels(["Action", "Shortcut", ""])
        self.hk_table.verticalHeader().setVisible(False)
        self.hk_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.hk_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.hk_table.setAlternatingRowColors(True)
        header = self.hk_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        self.hk_table.setColumnWidth(1, 175)
        self.hk_table.setColumnWidth(2, 40)

        hotkeys = cfg["hotkeys"]
        for row, (action, label) in enumerate(HOTKEY_LABELS):
            item = QTableWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, action)
            self.hk_table.setItem(row, 0, item)

            seq_edit = QKeySequenceEdit(QKeySequence(hotkeys.get(action, "")))
            if hasattr(seq_edit, "setMaximumSequenceLength"):
                seq_edit.setMaximumSequenceLength(1)
            seq_edit.keySequenceChanged.connect(lambda _seq: self._check_hotkey_conflicts())
            self._hotkey_edits[action] = seq_edit
            self.hk_table.setCellWidget(row, 1, seq_edit)

            clr_btn = QPushButton("×")
            clr_btn.setToolTip("Clear shortcut")
            clr_btn.setFixedWidth(30)
            clr_btn.clicked.connect(lambda _checked=False, ed=seq_edit: ed.clear())
            self.hk_table.setCellWidget(row, 2, clr_btn)
            self.hk_table.setRowHeight(row, 30)

        hk_v.addWidget(self.hk_table, stretch=1)

        hk_bar = QHBoxLayout()
        self.hk_conflict_label = QLabel("")
        self.hk_conflict_label.setStyleSheet("color: #f59e0b; font-size: 11px; font-weight: 600;")
        self.hk_conflict_label.setWordWrap(True)
        btn_reset_hk = QPushButton("Reset Hotkeys")
        btn_reset_hk.clicked.connect(self._reset_hotkeys)
        hk_bar.addWidget(self.hk_conflict_label, stretch=1)
        hk_bar.addWidget(btn_reset_hk)
        hk_v.addLayout(hk_bar)
        self.tabs.addTab(tab_hk, "Hotkeys")

        # --- Footer ---
        footer = QHBoxLayout()
        btn_reset_all = QPushButton("Reset All Defaults")
        btn_reset_all.clicked.connect(self._reset_all_defaults)

        self.btn_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Apply
            | QDialogButtonBox.StandardButton.Cancel
        )
        self.btn_box.accepted.connect(self._on_ok)
        self.btn_box.rejected.connect(self.reject)
        apply_btn = self.btn_box.button(QDialogButtonBox.StandardButton.Apply)
        if apply_btn is not None:
            apply_btn.clicked.connect(self._on_apply)

        footer.addWidget(btn_reset_all)
        footer.addStretch(1)
        footer.addWidget(self.btn_box)
        root.addLayout(footer)

    def _filter_hotkeys(self, text: str) -> None:
        needle = text.strip().lower()
        for row, (action, label) in enumerate(HOTKEY_LABELS):
            seq = self._hotkey_edits[action].keySequence().toString(QKeySequence.SequenceFormat.PortableText).lower()
            hide = bool(needle) and needle not in label.lower() and needle not in seq
            self.hk_table.setRowHidden(row, hide)

    def _check_hotkey_conflicts(self) -> list[str]:
        seen: dict[str, list[str]] = {}
        label_map = dict(HOTKEY_LABELS)
        for action, ed in self._hotkey_edits.items():
            seq = ed.keySequence().toString(QKeySequence.SequenceFormat.PortableText).strip()
            if seq:
                seen.setdefault(seq, []).append(action)

        dup_actions: set[str] = set()
        msgs: list[str] = []
        for seq, acts in seen.items():
            if len(acts) > 1:
                dup_actions.update(acts)
                names = ", ".join(label_map[a] for a in acts)
                msgs.append(f"{seq}: {names}")

        for action, ed in self._hotkey_edits.items():
            ed.setStyleSheet("border: 1px solid #f59e0b;" if action in dup_actions else "")

        self.hk_conflict_label.setText(f"Duplicate shortcut — {' | '.join(msgs)}" if msgs else "")
        return msgs

    def _reset_hotkeys(self) -> None:
        for action, default_seq in DEFAULT_HOTKEYS.items():
            if action in self._hotkey_edits:
                self._hotkey_edits[action].setKeySequence(QKeySequence(default_seq))
        self._check_hotkey_conflicts()

    def _reset_all_defaults(self) -> None:
        self.hwdec_combo.setCurrentText("auto-copy")
        self.seek_step_spin.setValue(5)
        self.offset_step_spin.setValue(100)
        self.font_px_spin.setValue(23)
        self.audio_shot_combo.setCurrentText("1920x1080")
        self.sbs_mode_combo.setCurrentIndex(0)
        self.sbs_depth_spin.setValue(12)
        self.chk_fit_window.setChecked(True)
        self.recent_files_spin.setValue(10)
        self.chk_reuse_instance.setChecked(False)
        self.chk_resume_playback.setChecked(True)
        self.chk_dblclick_fs.setChecked(False)
        self.chk_keep_top.setChecked(True)
        self.chk_auto_transcribe.setChecked(True)
        self.chk_waveform.setChecked(True)
        self.chk_burn_subs.setChecked(True)
        self.chk_copy_clip.setChecked(True)
        self.chk_strip_meta.setChecked(True)
        self.chk_invert_scrub.setChecked(False)
        self.chk_invert_vol.setChecked(False)
        self.screenshots_dir_edit.setText(str(Path.home() / "Pictures" / "Screenshots"))
        self.subtitled_dir_edit.setText(str(Path.home() / "Videos" / "Subtitled"))
        self.srt_mode_combo.setCurrentIndex(0)
        self.embed_mode_combo.setCurrentIndex(0)
        self.chk_auto_reembed.setChecked(True)
        self.backend_combo.setCurrentText("auto")
        self.device_combo.setCurrentText("auto")
        self.model_combo.setCurrentText("small")
        self.lang_combo.setCurrentText("auto")
        self.whisper_cli_edit.clear()
        self.whisper_model_edit.clear()
        self._reset_hotkeys()

    def collect_config(self) -> dict:
        hotkeys = {
            action: ed.keySequence().toString(QKeySequence.SequenceFormat.PortableText).strip()
            for action, ed in self._hotkey_edits.items()
        }
        return {
            "hwdec": self.hwdec_combo.currentText().strip() or "auto-copy",
            "seek_step_sec": self.seek_step_spin.value(),
            "offset_step_ms": self.offset_step_spin.value(),
            "sub_font_px": self.font_px_spin.value(),
            "audio_shot_size": self.audio_shot_combo.currentText().strip() or "1920x1080",
            "sbs_mode": str(self.sbs_mode_combo.currentData()),
            "sbs_depth_px": int(self.sbs_depth_spin.value()),
            "fit_window_to_video": self.chk_fit_window.isChecked(),
            "recent_files_limit": int(self.recent_files_spin.value()),
            "reuse_existing_instance": self.chk_reuse_instance.isChecked(),
            "resume_playback": self.chk_resume_playback.isChecked(),
            "double_click_fullscreen": self.chk_dblclick_fs.isChecked(),
            "auto_transcribe": self.chk_auto_transcribe.isChecked(),
            "keep_on_top_playing": self.chk_keep_top.isChecked(),
            "show_waveform": self.chk_waveform.isChecked(),
            "burn_subs_screenshot": self.chk_burn_subs.isChecked(),
            "copy_screenshot_clipboard": self.chk_copy_clip.isChecked(),
            "strip_png_metadata": self.chk_strip_meta.isChecked(),
            "invert_scrub_gesture": self.chk_invert_scrub.isChecked(),
            "invert_volume_gesture": self.chk_invert_vol.isChecked(),
            "screenshots_dir": self.screenshots_dir_edit.text().strip() or str(Path.home() / "Pictures" / "Screenshots"),
            "subtitled_dir": self.subtitled_dir_edit.text().strip() or str(Path.home() / "Videos" / "Subtitled"),
            "srt_export_mode": str(self.srt_mode_combo.currentData()),
            "video_embed_mode": str(self.embed_mode_combo.currentData()),
            "auto_reembed_edits": self.chk_auto_reembed.isChecked(),
            "backend": self.backend_combo.currentText().strip() or "auto",
            "device": self.device_combo.currentText().strip() or "auto",
            "model_size": self.model_combo.currentText().strip() or "small",
            "whisper_lang": self.lang_combo.currentText().strip() or "auto",
            "whisper_cli": self.whisper_cli_edit.text().strip(),
            "whisper_model": self.whisper_model_edit.text().strip(),
            "hotkeys": hotkeys,
        }

    def _on_apply(self) -> None:
        self.settings_applied.emit(self.collect_config())

    def _on_ok(self) -> None:
        self.settings_applied.emit(self.collect_config())
        self.accept()


class SrtMpvPlayer(QMainWindow):
    _mpv_duration_sig = pyqtSignal(int)
    _mpv_pause_sig = pyqtSignal(bool)
    _mpv_eof_sig = pyqtSignal(bool)
    _mpv_video_sig = pyqtSignal(bool)
    _mpv_hwdec_sig = pyqtSignal(str)
    _mpv_file_loaded_sig = pyqtSignal()
    _mpv_log_error_sig = pyqtSignal(str)
    _screenshot_raw_ready = pyqtSignal(str, str, str)
    _screenshot_done = pyqtSignal(str, bool, bool)
    _reembed_done = pyqtSignal(str, str, bool)

    def __init__(
        self,
        initial_file: Path | None = None,
        backend: str | None = None,
        model_size: str | None = None,
        device_pref: str | None = None,
        hwdec: str | None = None,
        audio_shot_size: str | None = None,
        whisper_cli: Path | None = None,
        whisper_model: Path | None = None,
        force_transcribe: bool = False,
        invert_gestures: bool | None = None,
    ) -> None:
        super().__init__()
        self.setWindowTitle("SRT MPV Player")
        self.setWindowIcon(load_app_icon())
        self.resize(1160, 560)
        self.setAcceptDrops(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self.settings = QSettings("srt-mpv-player", "srt-mpv-player")
        raw_backend = backend or str(self.settings.value("backend", "auto"))
        self.backend = "whisper-cpp" if raw_backend == "faster-whisper" else raw_backend
        self.model_size = model_size or str(self.settings.value("model_size", "small"))
        self.device_pref = device_pref or str(self.settings.value("device", "auto"))
        self.hwdec_pref = hwdec or str(self.settings.value("hwdec", "auto-copy"))
        self._audio_shot_spec = audio_shot_size or str(self.settings.value("audio_shot_size", "1920x1080"))
        self.audio_shot_size = parse_resolution(self._audio_shot_spec)
        saved_cli = str(self.settings.value("whisper_cli", "")).strip()
        saved_mod = str(self.settings.value("whisper_model", "")).strip()
        self.whisper_cli_arg = whisper_cli or (Path(saved_cli).expanduser() if saved_cli else None)
        self.whisper_model_arg = whisper_model or (Path(saved_mod).expanduser() if saved_mod else None)
        self.force_transcribe = force_transcribe
        legacy_invert = self.settings.value("invert_gestures", False, type=bool)
        self._invert_scrub_gesture = (
            invert_gestures
            if invert_gestures is not None
            else self.settings.value("invert_scrub_gesture", legacy_invert, type=bool)
        )
        self._invert_volume_gesture = (
            invert_gestures
            if invert_gestures is not None
            else self.settings.value("invert_volume_gesture", legacy_invert, type=bool)
        )
        self.scrub_gesture_sign = -1.0 if self._invert_scrub_gesture else 1.0
        self.volume_gesture_sign = -1.0 if self._invert_volume_gesture else 1.0

        self._screenshots_dir = Path(
            str(self.settings.value("screenshots_dir", str(Path.home() / "Pictures" / "Screenshots")))
        ).expanduser()
        self._subtitled_dir = Path(
            str(self.settings.value("subtitled_dir", str(Path.home() / "Videos" / "Subtitled")))
        ).expanduser()
        self._srt_export_mode = str(self.settings.value("srt_export_mode", "same_or_fallback"))
        self._video_embed_mode = str(self.settings.value("video_embed_mode", "embed_suffix"))
        self._auto_reembed_edits = self.settings.value("auto_reembed_edits", True, type=bool)
        self._strip_png_metadata = self.settings.value("strip_png_metadata", True, type=bool)
        self._seek_step_sec = max(1, min(60, int(self.settings.value("seek_step_sec", 5))))
        self._offset_step_ms = max(10, min(1000, int(self.settings.value("offset_step_ms", 100))))
        self._whisper_lang = str(self.settings.value("whisper_lang", "auto"))
        self._auto_transcribe: bool = self.settings.value("auto_transcribe", True, type=bool)
        self._fit_window_to_video: bool = self.settings.value("fit_window_to_video", True, type=bool)
        try:
            self._recent_files_limit: int = max(0, min(20, int(self.settings.value("recent_files_limit", 10))))
        except (TypeError, ValueError):
            self._recent_files_limit = 10
        raw_recent = self.settings.value("recent_files", [])
        if isinstance(raw_recent, str):
            self._recent_files: list[str] = [raw_recent] if raw_recent else []
        elif isinstance(raw_recent, list):
            self._recent_files = [str(x) for x in raw_recent if x]
        else:
            self._recent_files = []
        if self._recent_files_limit == 0:
            self._recent_files = []
        else:
            self._recent_files = self._recent_files[: self._recent_files_limit]
        self._reuse_existing_instance: bool = self.settings.value("reuse_existing_instance", False, type=bool)
        self._minimal_view: bool = self.settings.value("minimal_view", False, type=bool)
        self._sbs_mode: str = str(self.settings.value("sbs_mode", "auto")).lower()
        if self._sbs_mode not in ("auto", "force", "off"):
            self._sbs_mode = "auto"
        self._sbs_depth_px: int = max(-48, min(48, int(self.settings.value("sbs_depth_px", 12))))
        self._fit_pending: bool = False
        self._video_ar: float | None = None
        self._video_zoom_pct: int = 100
        self._resizing_for_aspect: bool = False
        self._resize_axis_hint: str = "w"
        self._last_programmatic_resize: tuple[int, int] | None = None
        self._initial_fit_target: tuple[int, int] | None = None
        self._transcribe_lock = TranscriptionLock()
        self._queued_transcribe_media: Path | None = None
        self._hotkeys: dict[str, str] = self._load_hotkeys()
        self._hotkey_seqs: dict[str, QKeySequence] = {}
        self._rebuild_hotkey_cache()
        self._show_remaining_time: bool = self.settings.value("show_remaining_time", False, type=bool)
        self._pending_thumb_req: tuple[str, int, float] | None = None

        self._pending_load: tuple[Path, bool] | None = (
            (initial_file, force_transcribe) if initial_file is not None else None
        )

        self._model_cache: dict = {}
        self._model_lock = threading.Lock()
        self._worker: BaseWhisperWorker | None = None
        self._retired_workers: list[BaseWhisperWorker] = []
        self._wave_worker: WaveformWorker | None = None
        self._retired_wave_workers: list[WaveformWorker] = []
        self._waveform_peaks: list[float] = []

        self._thumb_worker = ThumbnailWorker()
        self._thumb_cache: OrderedDict[tuple[str, int, int], QPixmap] = OrderedDict()
        self._hover_state: tuple[int, QPoint] | None = None
        self._hibernated: bool = False
        self._hibernated_pos_ms: int = 0
        self._waking_from_hibernate: bool = False
        self._cached_pos_ms: int = 0
        self._pos_cache_valid: bool = False
        self._chapters: list[tuple[int, str]] = []
        self._video_rotate_deg: int = 0
        self._video_hflip: bool = False
        self._loop_file: bool = False
        self._show_stats_overlay: bool = False
        self._resume_playback: bool = self.settings.value("resume_playback", True, type=bool)
        self._double_click_fullscreen: bool = self.settings.value("double_click_fullscreen", False, type=bool)

        self.current_media: Path | None = None
        self._srt_path: Path | None = None
        self._editing_row: int = -1
        self._edit_undo_stack: list[tuple[int, str, str]] = []
        self._edit_redo_stack: list[tuple[int, str, str]] = []
        self._track_seq: int = 0
        self._backend_label: str = ""
        self._util_label: str = ""
        self._hwdec_active: str = ""
        self._media_spec: str = ""
        self._last_lock_holder: int | None = None
        self._status_detail: str = ""
        self._buffered_ms: int = 0
        self._duration_ms: int = 0
        self._last_time_text: str = ""
        self._paused: bool = True
        self._eof: bool = False
        self._muted: bool = False
        self._ab_a_sec: float | None = None
        self._ab_b_sec: float | None = None

        self.cues: list[Cue] = []
        self.cue_starts: list[int] = []
        self.max_cue_dur: int = 0
        self.sub_offset_ms: int = 0
        self._sub_font_px: int = int(self.settings.value("sub_font_px", 23))
        self._show_subtitles: bool = self.settings.value("show_subtitles", True, type=bool)
        self._dragging_slider: bool = False
        self._drag_seek_ms: int | None = None
        self._last_sub_text: str = ""
        self._active_cue_idx: int = -1
        self._transcript_auto_scroll: bool = True
        self._programmatic_scroll: bool = False
        self._volume: float = max(0.0, min(1.0, float(self.settings.value("volume", 0.8))))
        self._playback_rate: float = float(self.settings.value("rate", 1.0))
        self._pre_fs_sidebar: bool = self.settings.value("show_transcript", False, type=bool)
        self._show_status_bar: bool = self.settings.value("show_status_bar", True, type=bool)
        self._keep_on_top_playing: bool = self.settings.value("keep_on_top_playing", True, type=bool)
        self._burn_subs_screenshot: bool = self.settings.value("burn_subs_screenshot", True, type=bool)
        self._copy_screenshot_clipboard: bool = self.settings.value("copy_screenshot_clipboard", True, type=bool)
        self._show_waveform: bool = self.settings.value("show_waveform", True, type=bool)
        raw_shaders = self.settings.value("active_shaders", [])
        if isinstance(raw_shaders, str):
            raw_shaders = [s for s in raw_shaders.split(",") if s]
        self._active_shaders: set[str] = {
            str(s) for s in (raw_shaders or []) if str(s) in SHADER_PRESET_MAP
        }
        raw_custom = self.settings.value("custom_shaders", [])
        if isinstance(raw_custom, str):
            raw_custom = [s for s in raw_custom.split("\n") if s]
        self._custom_shaders: list[str] = [str(s) for s in (raw_custom or []) if Path(str(s)).is_file()]
        raw_active_custom = self.settings.value("active_custom_shaders", [])
        if isinstance(raw_active_custom, str):
            raw_active_custom = [s for s in raw_active_custom.split("\n") if s]
        self._active_custom_shaders: set[str] = {
            str(s) for s in (raw_active_custom or []) if str(s) in self._custom_shaders
        }
        self._hdr_mode: str = str(self.settings.value("hdr_mode", "auto"))
        self._hdr_tone_mapping: str = str(self.settings.value("hdr_tone_mapping", "bt.2390"))
        self._hdr_target_peak: str = str(self.settings.value("hdr_target_peak", "auto"))
        self._hdr_screenshot_mode: str = str(self.settings.value("hdr_screenshot_mode", "tone_mapped"))
        self._hdr_badge: str = ""
        self._keep_above_active: bool = False
        self._embedded_sub_active: bool = False
        self._closing: bool = False

        self._gesture_axis: str | None = None
        self._pending_seek_ms: int | None = None

        def _mpv_log(loglevel: str, component: str, message: str) -> None:
            if self._closing or loglevel not in ("error", "fatal"):
                return
            clean = message.strip()
            if not clean:
                return
            if component == "libmpv_render" and "INVALID_ENUM" in clean:
                sys.stderr.write(f"mpv/{component}: {clean}\n")
                return
            self._mpv_log_error_sig.emit(f"mpv/{component}: {clean}")

        self.mpv = _create_slim_mpv(
            vo="libmpv",
            hwdec=self.hwdec_pref,
            keep_open="yes",
            idle="yes",
            osc=False,
            osd_level=0,
            sub_auto="no",
            sid="no",
            audio_display="no",
            input_default_bindings=False,
            input_vo_keyboard=False,
            volume=self._volume * 100.0,
            speed=self._playback_rate,
            log_handler=_mpv_log,
        )
        if self._active_shaders or self._active_custom_shaders:
            apply_shaders_to_mpv(self.mpv, self._active_shaders, self._active_custom_shaders)
        apply_hdr_to_mpv(
            self.mpv,
            self._hdr_mode,
            self._hdr_tone_mapping,
            self._hdr_target_peak,
        )
        self._bind_mpv_observers()

        self._build_ui()
        self.scrub_popup = ScrubPreviewPopup(self)
        self._restore_ui_state()
        if self._minimal_view:
            self._apply_minimal_view()
        self._bind_signals()
        self._bind_shortcuts()
        self._hotkey_actions: dict[str, Callable[[], None]] = {
            "play_pause": self.toggle_play,
            "seek_back": lambda: self.seek_relative(-self._seek_step_sec * 1000),
            "seek_fwd": lambda: self.seek_relative(self._seek_step_sec * 1000),
            "frame_back": lambda: self.step_frame(forward=False),
            "frame_fwd": lambda: self.step_frame(forward=True),
            "prev_cue": lambda: self.jump_cue(-1),
            "next_cue": lambda: self.jump_cue(1),
            "prev_chapter": lambda: self.jump_chapter(-1),
            "next_chapter": lambda: self.jump_chapter(1),
            "prev_file": lambda: self.open_sibling_media(-1),
            "next_file": lambda: self.open_sibling_media(1),
            "offset_back": lambda: self.adjust_offset(-self._offset_step_ms),
            "offset_fwd": lambda: self.adjust_offset(self._offset_step_ms),
            "toggle_subs": self.toggle_subtitles,
            "toggle_sidebar": lambda: self.btn_transcript.setChecked(not self.btn_transcript.isChecked()),
            "toggle_mute": self.toggle_mute,
            "toggle_keep_top": self.toggle_keep_on_top,
            "toggle_loop": self.toggle_loop_file,
            "rotate_cw": lambda: self.rotate_video(90),
            "toggle_stats": self.toggle_stats_overlay,
            "jump_to_time": self.open_jump_to_time_dialog,
            "reveal_file": self.reveal_current_file,
            "screenshot": self.save_screenshot,
            "fullscreen": self.toggle_fullscreen,
            "fs_controls": self._toggle_fs_controls,
            "minimal_view": self.toggle_minimal_view,
            "speed_down": lambda: self._step_playback_rate(-1),
            "speed_up": lambda: self._step_playback_rate(1),
            "font_up": lambda: self._adjust_font_size(2),
            "font_down": lambda: self._adjust_font_size(-2),
            "open_file": self._open_dialog,
            "filter_transcript": self._focus_transcript_filter,
            "copy_subtitle": self._copy_active_subtitle,
            "edit_cue": self._edit_current_cue,
            "undo_edit": self._undo_inline_edit,
            "redo_edit": self._redo_inline_edit,
            "open_settings": self.open_settings_dialog,
        }

        self._mpris = MprisBridge(self) if HAS_QT_DBUS else None

        self.sync_timer = QTimer(self)
        self.sync_timer.setInterval(40)
        self.sync_timer.timeout.connect(self._sync_subtitle)

        self._filter_timer = QTimer(self)
        self._filter_timer.setSingleShot(True)
        self._filter_timer.setInterval(120)
        self._filter_timer.timeout.connect(self._apply_transcript_filter)

        self._gesture_reset_timer = QTimer(self)
        self._gesture_reset_timer.setSingleShot(True)
        self._gesture_reset_timer.setInterval(180)
        self._gesture_reset_timer.timeout.connect(self._reset_gesture_axis)

        self._seek_commit_timer = QTimer(self)
        self._seek_commit_timer.setSingleShot(True)
        self._seek_commit_timer.setInterval(50)
        self._seek_commit_timer.timeout.connect(self._commit_gesture_seek)

        self._hud_clear_timer = QTimer(self)
        self._hud_clear_timer.setSingleShot(True)
        self._hud_clear_timer.setInterval(2000)
        self._hud_clear_timer.timeout.connect(lambda: self.render_view.set_hud_text(""))

        self._fs_hide_timer = QTimer(self)
        self._fs_hide_timer.setSingleShot(True)
        self._fs_hide_timer.setInterval(1800)
        self._fs_hide_timer.timeout.connect(self._on_fs_hide_timeout)

        self._minimal_hide_timer = QTimer(self)
        self._minimal_hide_timer.setSingleShot(True)
        self._minimal_hide_timer.setInterval(1800)
        self._minimal_hide_timer.timeout.connect(self._on_minimal_hide_timeout)

        self._lock_poll_timer = QTimer(self)
        self._lock_poll_timer.setInterval(1500)
        self._lock_poll_timer.timeout.connect(self._poll_transcribe_lock)

        self._thumb_debounce_timer = QTimer(self)
        self._thumb_debounce_timer.setSingleShot(True)
        self._thumb_debounce_timer.setInterval(50)
        self._thumb_debounce_timer.timeout.connect(self._dispatch_thumb_request)

        self._hibernate_timer = QTimer(self)
        self._hibernate_timer.setSingleShot(True)
        self._hibernate_timer.setInterval(30_000)
        self._hibernate_timer.timeout.connect(self._hibernate_idle)

        self._removable_watch_timer = QTimer(self)
        self._removable_watch_timer.setInterval(3_000)
        self._removable_watch_timer.timeout.connect(self._check_removable_media)

        self._sleep_signal_connected: bool = False
        if HAS_QT_DBUS and sys.platform.startswith("linux"):
            try:
                sys_bus = QDBusConnection.systemBus()
                if sys_bus.isConnected():
                    self._sleep_signal_connected = bool(
                        sys_bus.connect(
                            "org.freedesktop.login1",
                            "/org/freedesktop/login1",
                            "org.freedesktop.login1.Manager",
                            "PrepareForSleep",
                            self._on_prepare_for_sleep,
                        )
                    )
            except Exception:
                self._sleep_signal_connected = False

        self._reembed_debounce_timer = QTimer(self)
        self._reembed_debounce_timer.setSingleShot(True)
        self._reembed_debounce_timer.setInterval(2000)
        self._reembed_debounce_timer.timeout.connect(self._reembed_current_srt)

        self._drag_seek_timer = QTimer(self)
        self._drag_seek_timer.setSingleShot(True)
        self._drag_seek_timer.setInterval(60)
        self._drag_seek_timer.timeout.connect(self._commit_drag_seek)

        self._aspect_resize_timer = QTimer(self)
        self._aspect_resize_timer.setSingleShot(True)
        self._aspect_resize_timer.setInterval(100)
        self._aspect_resize_timer.timeout.connect(self._snap_window_to_video_aspect)

        self._stats_timer = QTimer(self)
        self._stats_timer.setInterval(500)
        self._stats_timer.timeout.connect(self._refresh_stats_overlay)

    def _bind_mpv_observers(self) -> None:
        @self.mpv.property_observer("time-pos")
        def _on_time_pos(_name, value) -> None:
            if not self._closing and value is not None:
                self._cached_pos_ms = max(0, int(round(value * 1000)))
                self._pos_cache_valid = True

        @self.mpv.property_observer("duration")
        def _on_dur(_name, value) -> None:
            if not self._closing:
                self._mpv_duration_sig.emit(int(round(value * 1000)) if value else 0)

        @self.mpv.property_observer("pause")
        def _on_pause(_name, value) -> None:
            if not self._closing and value is not None:
                self._mpv_pause_sig.emit(bool(value))

        @self.mpv.property_observer("eof-reached")
        def _on_eof(_name, value) -> None:
            if not self._closing:
                self._mpv_eof_sig.emit(bool(value))

        @self.mpv.property_observer("video-params")
        def _on_vparams(_name, value) -> None:
            if not self._closing:
                self._mpv_video_sig.emit(value is not None)

        @self.mpv.property_observer("hwdec-current")
        def _on_hwdec(_name, value) -> None:
            if not self._closing:
                self._mpv_hwdec_sig.emit(str(value or ""))

        @self.mpv.event_callback("file-loaded")
        def _on_file_loaded(_event) -> None:
            if not self._closing:
                self._mpv_file_loaded_sig.emit()

    def _build_ui(self) -> None:
        self.splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.splitter.setHandleWidth(2)
        self.setCentralWidget(self.splitter)

        mono_font = QFont("monospace")
        mono_font.setStyleHint(QFont.StyleHint.Monospace)

        # Left: main player
        player_pane = QWidget(self.splitter)
        self.player_layout = QVBoxLayout(player_pane)
        self.player_layout.setContentsMargins(2, 2, 2, 2)
        self.player_layout.setSpacing(2)

        self.top_bar = QWidget()
        top_v = QVBoxLayout(self.top_bar)
        top_v.setContentsMargins(0, 0, 0, 0)
        top_v.setSpacing(2)

        self.status_label = QLabel(
            f"Drop media or Ctrl+O (libmpv/{self.hwdec_pref})  •  Click: play/pause  •  Ctrl+←/→: frame  •  F: fullscreen"
        )
        self.status_label.setStyleSheet("color: #8e96a4; font-size: 11px;")
        self.status_label.setMinimumWidth(0)
        self.status_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        top_v.addWidget(self.status_label)

        self.transcribe_bar = QProgressBar()
        self.transcribe_bar.setFixedHeight(3)
        self.transcribe_bar.setTextVisible(False)
        self.transcribe_bar.setVisible(False)
        self.transcribe_bar.setStyleSheet(
            "QProgressBar { background: #262626; border: none; border-radius: 1px; }"
            "QProgressBar::chunk { background: #3b82f6; border-radius: 1px; }"
        )
        top_v.addWidget(self.transcribe_bar)
        self.player_layout.addWidget(self.top_bar)

        self.render_view = MpvRenderView(self.mpv)
        self.render_view.set_font_px(self._sub_font_px)
        self.render_view.set_show_subtitles(self._show_subtitles)
        self.render_view.set_show_waveform(self._show_waveform)
        self.render_view.set_sbs_depth_px(self._sbs_depth_px)
        self.render_view._double_click_fullscreen = self._double_click_fullscreen
        self.player_layout.addWidget(self.render_view, stretch=1)

        # Compact MPC-HC / Qute Theater transport strip
        self.controls_bar = QWidget()
        self.controls_bar.setMinimumWidth(0)
        self.controls_bar.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        ctrl_v = QVBoxLayout(self.controls_bar)
        ctrl_v.setContentsMargins(0, 2, 0, 0)
        ctrl_v.setSpacing(2)

        self.seek_slider = ClickSlider(Qt.Orientation.Horizontal)
        self.seek_slider.setRange(0, 0)
        self.seek_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.seek_slider.set_show_waveform(self._show_waveform)
        ctrl_v.addWidget(self.seek_slider)

        btn_style = (
            "QPushButton { background: transparent; border: 1px solid transparent; border-radius: 3px; padding: 2px; }"
            "QPushButton:hover { background: #252932; border-color: #363c4a; }"
            "QPushButton:checked { background: #1e3a5f; border-color: #3b82f6; }"
        )

        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(3)
        ctrl_row.setContentsMargins(0, 0, 0, 0)

        self.btn_play = QPushButton()
        self.btn_play.setIcon(theme_icon("media-playback-start", QStyle.StandardPixmap.SP_MediaPlay))
        self.btn_play.setToolTip("Play / Pause (Space)")
        self.btn_play.setFixedSize(26, 24)
        self.btn_play.setStyleSheet(btn_style)

        self.btn_stop = QPushButton()
        self.btn_stop.setIcon(theme_icon("media-playback-stop", QStyle.StandardPixmap.SP_MediaStop))
        self.btn_stop.setToolTip("Stop")
        self.btn_stop.setFixedSize(26, 24)
        self.btn_stop.setStyleSheet(btn_style)

        self.btn_prev_cue = QPushButton()
        self.btn_prev_cue.setIcon(theme_icon("media-skip-backward", QStyle.StandardPixmap.SP_MediaSkipBackward))
        self.btn_prev_cue.setToolTip("Previous subtitle cue (Alt+Left)")
        self.btn_prev_cue.setFixedSize(26, 24)
        self.btn_prev_cue.setStyleSheet(btn_style)

        self.btn_next_cue = QPushButton()
        self.btn_next_cue.setIcon(theme_icon("media-skip-forward", QStyle.StandardPixmap.SP_MediaSkipForward))
        self.btn_next_cue.setToolTip("Next subtitle cue (Alt+Right)")
        self.btn_next_cue.setFixedSize(26, 24)
        self.btn_next_cue.setStyleSheet(btn_style)

        self.btn_frame_back = QPushButton()
        self.btn_frame_back.setIcon(make_frame_step_icon(forward=False))
        self.btn_frame_back.setToolTip("Step backward 1 frame (Ctrl+Left)")
        self.btn_frame_back.setFixedSize(24, 24)
        self.btn_frame_back.setStyleSheet(btn_style)

        self.btn_frame_fwd = QPushButton()
        self.btn_frame_fwd.setIcon(make_frame_step_icon(forward=True))
        self.btn_frame_fwd.setToolTip("Step forward 1 frame (Ctrl+Right)")
        self.btn_frame_fwd.setFixedSize(24, 24)
        self.btn_frame_fwd.setStyleSheet(btn_style)

        loop_btn_style = btn_style + " QPushButton { font-size: 11px; font-weight: 600; color: #b8c2d1; }"
        self.btn_loop_a = QPushButton("[")
        self.btn_loop_a.setCheckable(True)
        self.btn_loop_a.setToolTip("Set A-B loop start (L)")
        self.btn_loop_a.setFixedSize(20, 24)
        self.btn_loop_a.setStyleSheet(loop_btn_style)

        self.btn_loop_b = QPushButton("]")
        self.btn_loop_b.setCheckable(True)
        self.btn_loop_b.setToolTip("Set A-B loop end / clear (L)")
        self.btn_loop_b.setFixedSize(20, 24)
        self.btn_loop_b.setStyleSheet(loop_btn_style)

        self.time_label = QLabel("00:00 / 00:00")
        self.time_label.setFont(mono_font)
        self.time_label.setCursor(Qt.CursorShape.PointingHandCursor)
        self.time_label.setToolTip("Click to toggle elapsed / remaining time")
        self.time_label.setStyleSheet("color: #aeb6c4; font-size: 11px; padding: 0 4px;")
        self.time_label.installEventFilter(self)

        self.rate_combo = QComboBox()
        for r in PLAYBACK_RATES:
            self.rate_combo.addItem(f"{r:g}x", r)
        nearest_idx = min(range(len(PLAYBACK_RATES)), key=lambda i: abs(PLAYBACK_RATES[i] - self._playback_rate))
        self.rate_combo.setCurrentIndex(nearest_idx)
        self._playback_rate = PLAYBACK_RATES[nearest_idx]
        self.rate_combo.setToolTip("Playback speed ([ / ])")
        self.rate_combo.setFixedSize(56, 22)
        self.rate_combo.setStyleSheet(
            "QComboBox { background: #1d2129; color: #cbd5e1; border: 1px solid #2f3542; "
            "border-radius: 3px; font-size: 11px; padding: 0 4px; }"
        )

        self.offset_label = QLabel("0ms")
        self.offset_label.setToolTip("Subtitle sync offset (z / x)")
        self.offset_label.setStyleSheet("color: #7d8590; font-size: 11px; padding: 0 2px;")

        self.btn_transcript = QPushButton()
        self.btn_transcript.setIcon(theme_icon("view-list-text", QStyle.StandardPixmap.SP_FileDialogDetailedView))
        self.btn_transcript.setCheckable(True)
        self.btn_transcript.setChecked(self._pre_fs_sidebar)
        self.btn_transcript.setToolTip("Toggle transcript sidebar — double-click row to edit (T)")
        self.btn_transcript.setFixedSize(26, 24)
        self.btn_transcript.setStyleSheet(btn_style)

        self.btn_mute = QPushButton()
        self.btn_mute.setIcon(theme_icon("audio-volume-high", QStyle.StandardPixmap.SP_MediaVolume))
        self.btn_mute.setToolTip("Mute / Unmute (M)")
        self.btn_mute.setFixedSize(24, 24)
        self.btn_mute.setStyleSheet(btn_style)

        self.vol_slider = WedgeVolumeSlider()
        self.vol_slider.setValue(int(round(self._volume * 100)))

        for w in (
            self.btn_play,
            self.btn_stop,
            self.btn_prev_cue,
            self.btn_next_cue,
            self.btn_frame_back,
            self.btn_frame_fwd,
            self.btn_loop_a,
            self.btn_loop_b,
            self.rate_combo,
            self.btn_transcript,
            self.btn_mute,
        ):
            w.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        ctrl_row.addWidget(self.btn_play)
        ctrl_row.addWidget(self.btn_stop)
        ctrl_row.addWidget(make_divider())
        ctrl_row.addWidget(self.btn_prev_cue)
        ctrl_row.addWidget(self.btn_next_cue)
        ctrl_row.addWidget(make_divider())
        ctrl_row.addWidget(self.btn_frame_back)
        ctrl_row.addWidget(self.btn_frame_fwd)
        ctrl_row.addWidget(make_divider())
        ctrl_row.addWidget(self.btn_loop_a)
        ctrl_row.addWidget(self.btn_loop_b)
        ctrl_row.addWidget(self.time_label)
        ctrl_row.addWidget(self.rate_combo)
        ctrl_row.addStretch(1)
        ctrl_row.addWidget(self.offset_label)
        ctrl_row.addWidget(self.btn_transcript)
        ctrl_row.addWidget(make_divider())
        ctrl_row.addWidget(self.btn_mute)
        ctrl_row.addWidget(self.vol_slider)
        ctrl_v.addLayout(ctrl_row)

        self.player_layout.addWidget(self.controls_bar)

        # Right: clickable & inline-editable synced transcript sidebar
        self.transcript_panel = QWidget(self.splitter)
        t_layout = QVBoxLayout(self.transcript_panel)
        t_layout.setContentsMargins(2, 2, 2, 2)
        t_layout.setSpacing(4)

        self.transcript_filter = QLineEdit()
        self.transcript_filter.setPlaceholderText("Filter transcript (Ctrl+F)...")
        self.transcript_filter.setClearButtonEnabled(True)
        self.transcript_filter.setAcceptDrops(False)
        self.transcript_filter.installEventFilter(self)
        t_layout.addWidget(self.transcript_filter)

        self.transcript_list = QListWidget()
        self.transcript_list.setWordWrap(True)
        self.transcript_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.transcript_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.transcript_list.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.transcript_list.setAcceptDrops(False)
        self.transcript_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.transcript_list.setStyleSheet(
            "QListWidget { background-color: #161616; color: #d8d8d8; border: 1px solid #2a2a2a; "
            "border-radius: 6px; padding: 4px; font-size: 12px; }"
            "QListWidget::item { padding: 5px 7px; border-radius: 4px; }"
            "QListWidget::item:selected { background-color: #264f78; color: #ffffff; }"
            "QListWidget::item:hover:!selected { background-color: #242424; }"
        )
        t_layout.addWidget(self.transcript_list, stretch=1)

        self.inline_editor = QPlainTextEdit(self.transcript_panel)
        self.inline_editor.setVisible(False)
        self.inline_editor.setTabChangesFocus(True)
        self.inline_editor.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.inline_editor.setStyleSheet(
            "QPlainTextEdit { background: #0f172a; color: #f8fafc; border: 1px solid #38bdf8; "
            "border-radius: 4px; padding: 3px 5px; font-size: 12px; }"
        )
        self.inline_editor.installEventFilter(self)

        self.top_bar.setVisible(self._show_status_bar)
        self.transcript_panel.setVisible(self._pre_fs_sidebar)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 0)
        self.splitter.setSizes([820, 340])

    def _restore_ui_state(self) -> None:
        geom = self.settings.value("geometry")
        if geom:
            self.restoreGeometry(geom)
        sizes = self.settings.value("splitter_sizes")
        if isinstance(sizes, list) and len(sizes) == 2:
            try:
                self.splitter.setSizes([int(sizes[0]), int(sizes[1])])
            except (TypeError, ValueError):
                pass

    def _bind_signals(self) -> None:
        self._mpv_duration_sig.connect(self._on_duration)
        self._mpv_pause_sig.connect(self._on_pause_changed)
        self._mpv_eof_sig.connect(self._on_eof_changed)
        self._mpv_video_sig.connect(self._on_video_detected)
        self._mpv_hwdec_sig.connect(self._on_hwdec_changed)
        self._mpv_file_loaded_sig.connect(self._on_mpv_file_loaded)
        self._mpv_log_error_sig.connect(self._on_mpv_error)
        self._thumb_worker.thumb_ready.connect(self._on_thumb_ready)
        self._reembed_done.connect(self._on_reembed_done)

        self.render_view.gl_ready.connect(self._on_gl_ready)
        self.render_view.gl_error.connect(self._on_mpv_error)

        self.btn_play.clicked.connect(self.toggle_play)
        self.btn_stop.clicked.connect(self.stop_playback)
        self.btn_prev_cue.clicked.connect(lambda: self.jump_cue(-1))
        self.btn_next_cue.clicked.connect(lambda: self.jump_cue(1))
        self.btn_frame_back.clicked.connect(lambda: self.step_frame(forward=False))
        self.btn_frame_fwd.clicked.connect(lambda: self.step_frame(forward=True))
        self.btn_loop_a.clicked.connect(self._set_loop_a_here)
        self.btn_loop_b.clicked.connect(self._set_loop_b_or_toggle)
        self.btn_transcript.toggled.connect(self._on_transcript_toggled)
        self.btn_mute.clicked.connect(self.toggle_mute)
        self.rate_combo.currentIndexChanged.connect(
            lambda idx: self.set_playback_rate(self.rate_combo.itemData(idx))
        )

        self.render_view.open_requested.connect(self._open_dialog)
        self.render_view.reveal_file_requested.connect(self.reveal_current_file)
        self.render_view.settings_requested.connect(self.open_settings_dialog)
        self.render_view.transcribe_requested.connect(self._manual_transcribe)
        self.render_view.auto_transcribe_toggle_requested.connect(self.toggle_auto_transcribe)
        self.render_view.cancel_queued_transcribe_requested.connect(self._cancel_queued_transcription)
        self.render_view.sbs_mode_selected.connect(self.set_sbs_mode)
        self.render_view.sbs_depth_selected.connect(self.set_sbs_depth_px)
        self.render_view.screenshot_requested.connect(self.save_screenshot)
        self.render_view.fullscreen_requested.connect(self.toggle_fullscreen)
        self.render_view.minimal_view_toggle_requested.connect(self.toggle_minimal_view)
        self.render_view.speed_step_requested.connect(self._step_playback_rate)
        self.render_view.speed_set_requested.connect(self.set_playback_rate)
        self.render_view.zoom_set_requested.connect(self.set_video_zoom)
        self.render_view.shader_toggled.connect(self.toggle_shader)
        self.render_view.custom_shader_toggled.connect(self.toggle_custom_shader)
        self.render_view.custom_shader_import_requested.connect(self.import_custom_shader)
        self.render_view.shaders_clear_requested.connect(self.clear_shaders)
        self.render_view.sibling_file_requested.connect(self.open_sibling_media)
        self.render_view.chapter_selected.connect(self.seek_to_chapter)
        self.render_view.chapter_step_requested.connect(self.jump_chapter)
        self.render_view.rotate_requested.connect(self.rotate_video)
        self.render_view.flip_toggle_requested.connect(self.toggle_video_flip)
        self.render_view.transform_reset_requested.connect(self.reset_video_transform)
        self.render_view.loop_file_toggle_requested.connect(self.toggle_loop_file)
        self.render_view.jump_to_time_requested.connect(self.open_jump_to_time_dialog)
        self.render_view.stats_toggle_requested.connect(self.toggle_stats_overlay)
        self.render_view.hdr_mode_selected.connect(self.set_hdr_mode)
        self.render_view.hdr_tonemap_selected.connect(self.set_hdr_tone_mapping)
        self.render_view.hdr_peak_selected.connect(self.set_hdr_target_peak)
        self.render_view.hdr_screenshot_mode_selected.connect(self.set_hdr_screenshot_mode)
        self.render_view.play_pause_requested.connect(self.toggle_play)
        self.render_view.subtitles_toggle_requested.connect(self.toggle_subtitles)
        self.render_view.font_step_requested.connect(self._adjust_font_size)
        self.render_view.transcript_toggle_requested.connect(
            lambda: self.btn_transcript.setChecked(not self.btn_transcript.isChecked())
        )
        self.render_view.mute_toggle_requested.connect(self.toggle_mute)
        self.render_view.keep_on_top_toggle_requested.connect(self.toggle_keep_on_top)
        self.render_view.status_bar_toggle_requested.connect(self.toggle_status_bar)
        self.render_view.burn_subs_toggle_requested.connect(self.toggle_burn_subs)
        self.render_view.copy_clip_toggle_requested.connect(self.toggle_copy_clip)
        self.render_view.waveform_toggle_requested.connect(self.toggle_waveform)
        self.render_view.audio_track_selected.connect(self.select_audio_track)
        self.render_view.embedded_sub_selected.connect(self.select_embedded_sub)
        self.render_view.fs_pointer_moved.connect(self._on_fs_pointer_moved)
        self.render_view.sbs_seek_requested.connect(self.seek_to)
        self.render_view.recent_file_selected.connect(lambda p: self.load_media(Path(p)))
        self.render_view.clear_recent_requested.connect(self._clear_recent_files)
        self.render_view.live3d_requested.connect(self._launch_live3d_subprocess)

        self._screenshot_raw_ready.connect(self._burn_and_save_screenshot)
        self._screenshot_done.connect(self._on_screenshot_done)

        self.transcript_list.itemClicked.connect(self._on_transcript_click)
        self.transcript_list.verticalScrollBar().valueChanged.connect(self._on_transcript_scrolled)
        self.transcript_list.itemDoubleClicked.connect(self._begin_inline_edit)
        self.transcript_list.customContextMenuRequested.connect(self._on_transcript_menu)
        self.transcript_filter.textChanged.connect(lambda _: self._filter_timer.start())

        self.seek_slider.sliderPressed.connect(lambda: setattr(self, "_dragging_slider", True))
        self.seek_slider.sliderReleased.connect(self._on_seek_release)
        self.seek_slider.sliderMoved.connect(self._on_seek_drag)
        self.seek_slider.hover_moved.connect(self._on_scrub_hover)
        self.seek_slider.hover_left.connect(self._on_scrub_leave)

        self.vol_slider.valueChanged.connect(lambda v: self.set_volume(v / 100.0))

    def _load_hotkeys(self) -> dict[str, str]:
        hk: dict[str, str] = {}
        for action, default_seq in DEFAULT_HOTKEYS.items():
            val = self.settings.value(f"hotkeys/{action}", None)
            hk[action] = default_seq if val is None else str(val).strip()
        return hk

    def _rebuild_hotkey_cache(self) -> None:
        self._hotkey_seqs = {
            act: QKeySequence(seq)
            for act, seq in self._hotkeys.items()
            if seq and seq.strip()
        }

    def _hotkey_label(self, action: str) -> str:
        return self._hotkeys.get(action, "") or "Unbound"

    def _bind_shortcuts(self) -> None:
        self._refresh_hotkey_tooltips()

    def _refresh_hotkey_tooltips(self) -> None:
        self.btn_play.setToolTip(f"Play / Pause ({self._hotkey_label('play_pause')})")
        self.btn_prev_cue.setToolTip(f"Previous subtitle cue ({self._hotkey_label('prev_cue')})")
        self.btn_next_cue.setToolTip(f"Next subtitle cue ({self._hotkey_label('next_cue')})")
        self.btn_frame_back.setToolTip(f"Step backward 1 frame ({self._hotkey_label('frame_back')})")
        self.btn_frame_fwd.setToolTip(f"Step forward 1 frame ({self._hotkey_label('frame_fwd')})")
        self.btn_loop_a.setToolTip(f"Set A-B loop start ({self._hotkey_label('toggle_ab_loop')})")
        self.btn_loop_b.setToolTip(f"Set A-B loop end / clear ({self._hotkey_label('toggle_ab_loop')})")
        self.btn_transcript.setToolTip(
            f"Toggle transcript sidebar — double-click row to edit ({self._hotkey_label('toggle_sidebar')})"
        )
        self.btn_mute.setToolTip(f"Mute / Unmute ({self._hotkey_label('toggle_mute')})")
        self.rate_combo.setToolTip(
            f"Playback speed ({self._hotkey_label('speed_down')} / {self._hotkey_label('speed_up')})"
        )
        self.offset_label.setToolTip(
            f"Subtitle sync offset ({self._hotkey_label('offset_back')} / {self._hotkey_label('offset_fwd')})"
        )
        self.transcript_filter.setPlaceholderText(
            f"Filter transcript ({self._hotkey_label('filter_transcript')})..."
        )

    def _current_settings_dict(self) -> dict:
        return {
            "hwdec": self.hwdec_pref,
            "seek_step_sec": self._seek_step_sec,
            "offset_step_ms": self._offset_step_ms,
            "sub_font_px": self._sub_font_px,
            "audio_shot_size": self._audio_shot_spec,
            "sbs_mode": self._sbs_mode,
            "sbs_depth_px": self._sbs_depth_px,
            "fit_window_to_video": self._fit_window_to_video,
            "recent_files_limit": self._recent_files_limit,
            "reuse_existing_instance": self._reuse_existing_instance,
            "resume_playback": self._resume_playback,
            "double_click_fullscreen": self._double_click_fullscreen,
            "auto_transcribe": self._auto_transcribe,
            "keep_on_top_playing": self._keep_on_top_playing,
            "show_waveform": self._show_waveform,
            "burn_subs_screenshot": self._burn_subs_screenshot,
            "copy_screenshot_clipboard": self._copy_screenshot_clipboard,
            "strip_png_metadata": self._strip_png_metadata,
            "invert_scrub_gesture": self._invert_scrub_gesture,
            "invert_volume_gesture": self._invert_volume_gesture,
            "screenshots_dir": str(self._screenshots_dir),
            "subtitled_dir": str(self._subtitled_dir),
            "srt_export_mode": self._srt_export_mode,
            "video_embed_mode": self._video_embed_mode,
            "auto_reembed_edits": self._auto_reembed_edits,
            "backend": self.backend,
            "device": self.device_pref,
            "model_size": self.model_size,
            "whisper_lang": self._whisper_lang,
            "whisper_cli": str(self.whisper_cli_arg) if self.whisper_cli_arg else "",
            "whisper_model": str(self.whisper_model_arg) if self.whisper_model_arg else "",
            "hotkeys": dict(self._hotkeys),
        }

    def open_settings_dialog(self) -> None:
        self.render_view.unsetCursor()
        try:
            dlg = SettingsDialog(self._current_settings_dict(), self)
            dlg.settings_applied.connect(self._apply_settings)
            dlg.exec()
        finally:
            if self.render_view.is_sbs_active():
                self.render_view.setCursor(Qt.CursorShape.BlankCursor)

    def _apply_settings(self, cfg: dict) -> None:
        old_hwdec = self.hwdec_pref
        self.hwdec_pref = cfg["hwdec"]
        self._seek_step_sec = int(cfg["seek_step_sec"])
        self._offset_step_ms = int(cfg["offset_step_ms"])
        self._sub_font_px = int(cfg["sub_font_px"])
        self.render_view.set_font_px(self._sub_font_px)

        self._audio_shot_spec = cfg["audio_shot_size"]
        self.audio_shot_size = parse_resolution(self._audio_shot_spec)

        self._sbs_mode = str(cfg.get("sbs_mode", "auto"))
        self._sbs_depth_px = max(-48, min(48, int(cfg.get("sbs_depth_px", 12))))
        self.render_view.set_sbs_depth_px(self._sbs_depth_px)
        self._fit_window_to_video = bool(cfg.get("fit_window_to_video", True))
        self._recent_files_limit = max(0, min(20, int(cfg.get("recent_files_limit", 10))))
        if self._recent_files_limit == 0:
            self._recent_files.clear()
        else:
            self._recent_files = self._recent_files[: self._recent_files_limit]
        self._reuse_existing_instance = bool(cfg.get("reuse_existing_instance", False))
        self._resume_playback = bool(cfg.get("resume_playback", True))
        self._double_click_fullscreen = bool(cfg.get("double_click_fullscreen", False))
        self.render_view._double_click_fullscreen = self._double_click_fullscreen
        if not self._double_click_fullscreen:
            self.render_view._click_timer.stop()
        self._auto_transcribe = bool(cfg.get("auto_transcribe", True))
        self._update_sbs_state()
        self._keep_on_top_playing = bool(cfg["keep_on_top_playing"])
        self._update_keep_above()

        wave = bool(cfg["show_waveform"])
        if wave != self._show_waveform:
            self._show_waveform = wave
            self.seek_slider.set_show_waveform(wave)
            self.render_view.set_show_waveform(wave)
            if wave and self.current_media is not None and not self.render_view.has_video() and not self._waveform_peaks:
                self._start_waveform(self.current_media)

        self._burn_subs_screenshot = bool(cfg["burn_subs_screenshot"])
        self._copy_screenshot_clipboard = bool(cfg["copy_screenshot_clipboard"])
        self._strip_png_metadata = bool(cfg["strip_png_metadata"])
        self._invert_scrub_gesture = bool(cfg["invert_scrub_gesture"])
        self._invert_volume_gesture = bool(cfg["invert_volume_gesture"])
        self.scrub_gesture_sign = -1.0 if self._invert_scrub_gesture else 1.0
        self.volume_gesture_sign = -1.0 if self._invert_volume_gesture else 1.0

        self._screenshots_dir = Path(cfg["screenshots_dir"]).expanduser()
        self._subtitled_dir = Path(cfg["subtitled_dir"]).expanduser()
        self._srt_export_mode = cfg["srt_export_mode"]
        self._video_embed_mode = cfg["video_embed_mode"]
        self._auto_reembed_edits = bool(cfg["auto_reembed_edits"])

        old_model = self.model_size
        self.backend = "whisper-cpp" if cfg["backend"] == "faster-whisper" else cfg["backend"]
        self.device_pref = cfg["device"]
        self.model_size = cfg["model_size"]
        self._whisper_lang = cfg["whisper_lang"]
        self.whisper_cli_arg = Path(cfg["whisper_cli"]).expanduser() if cfg["whisper_cli"] else None
        self.whisper_model_arg = Path(cfg["whisper_model"]).expanduser() if cfg["whisper_model"] else None

        self._hotkeys = dict(cfg["hotkeys"])
        self._rebuild_hotkey_cache()
        self._refresh_hotkey_tooltips()

        if self.hwdec_pref != old_hwdec:
            try:
                self.mpv.hwdec = self.hwdec_pref
                QTimer.singleShot(250, self._poll_hwdec)
            except Exception:
                pass

        self._persist_settings()
        if self.model_size != old_model and not self.whisper_model_arg:
            self._ensure_model_downloaded(self.model_size)
        else:
            self._show_hud("Settings saved")

    def _persist_settings(self) -> None:
        self.settings.setValue("hwdec", self.hwdec_pref)
        self.settings.setValue("seek_step_sec", self._seek_step_sec)
        self.settings.setValue("offset_step_ms", self._offset_step_ms)
        self.settings.setValue("sub_font_px", self._sub_font_px)
        if hasattr(self, "_sub_pill_alpha"):
            self.settings.setValue("sub_pill_alpha", self._sub_pill_alpha)
        if hasattr(self, "_sub_text_outline"):
            self.settings.setValue("sub_text_outline", self._sub_text_outline)
        self.settings.setValue("audio_shot_size", self._audio_shot_spec)
        self.settings.setValue("sbs_mode", self._sbs_mode)
        self.settings.setValue("sbs_depth_px", self._sbs_depth_px)
        self.settings.setValue("fit_window_to_video", self._fit_window_to_video)
        self.settings.setValue("recent_files_limit", self._recent_files_limit)
        self.settings.setValue("recent_files", self._recent_files)
        self.settings.setValue("reuse_existing_instance", self._reuse_existing_instance)
        self.settings.setValue("resume_playback", self._resume_playback)
        self.settings.setValue("double_click_fullscreen", self._double_click_fullscreen)
        self.settings.setValue("minimal_view", self._minimal_view)
        self.settings.setValue("auto_transcribe", self._auto_transcribe)
        self.settings.setValue("keep_on_top_playing", self._keep_on_top_playing)
        self.settings.setValue("show_waveform", self._show_waveform)
        self.settings.setValue("show_status_bar", self._show_status_bar)
        self.settings.setValue("active_shaders", sorted(self._active_shaders))
        self.settings.setValue("custom_shaders", self._custom_shaders)
        self.settings.setValue("active_custom_shaders", sorted(self._active_custom_shaders))
        self.settings.setValue("hdr_mode", self._hdr_mode)
        self.settings.setValue("hdr_tone_mapping", self._hdr_tone_mapping)
        self.settings.setValue("hdr_target_peak", str(self._hdr_target_peak))
        self.settings.setValue("hdr_screenshot_mode", self._hdr_screenshot_mode)
        self.settings.setValue("burn_subs_screenshot", self._burn_subs_screenshot)
        self.settings.setValue("copy_screenshot_clipboard", self._copy_screenshot_clipboard)
        self.settings.setValue("strip_png_metadata", self._strip_png_metadata)
        self.settings.setValue("invert_scrub_gesture", self._invert_scrub_gesture)
        self.settings.setValue("invert_volume_gesture", self._invert_volume_gesture)
        self.settings.setValue("screenshots_dir", str(self._screenshots_dir))
        self.settings.setValue("subtitled_dir", str(self._subtitled_dir))
        self.settings.setValue("srt_export_mode", self._srt_export_mode)
        self.settings.setValue("video_embed_mode", self._video_embed_mode)
        self.settings.setValue("auto_reembed_edits", self._auto_reembed_edits)
        self.settings.setValue("backend", self.backend)
        self.settings.setValue("device", self.device_pref)
        self.settings.setValue("model_size", self.model_size)
        self.settings.setValue("whisper_lang", self._whisper_lang)
        self.settings.setValue("whisper_cli", str(self.whisper_cli_arg) if self.whisper_cli_arg else "")
        self.settings.setValue("whisper_model", str(self.whisper_model_arg) if self.whisper_model_arg else "")
        for action, seq in self._hotkeys.items():
            self.settings.setValue(f"hotkeys/{action}", seq)

    def _update_time_label(self, cur_ms: int, tot_ms: int) -> None:
        if self._show_remaining_time and tot_ms > 0:
            text = f"-{fmt_time(max(0, tot_ms - cur_ms))} / {fmt_time(tot_ms)}"
        else:
            text = f"{fmt_time(cur_ms)} / {fmt_time(tot_ms)}"
        if text != self._last_time_text:
            self._last_time_text = text
            self.time_label.setText(text)

    def step_frame(self, forward: bool) -> None:
        if self.current_media is None:
            return
        if not self.render_view.has_video():
            self._show_hud("Frame step: video only")
            return
        if self._hibernated:
            self._wake_from_hibernate(play=False)
            QTimer.singleShot(140, lambda fwd=forward: self.step_frame(fwd))
            return
        try:
            self.mpv.command("frame-step" if forward else "frame-back-step")
        except Exception as exc:
            self._show_hud(f"Frame step error: {exc}")
            return
        self._paused = True
        self._refresh_playback_ui()
        self._show_hud("+1 frame" if forward else "-1 frame")
        QTimer.singleShot(60, self._sync_subtitle)

    def _thumb_bucket_step(self) -> int:
        dur_s = max(1, self._duration_ms // 1000)
        return max(1, min(10, int(round(dur_s / 120.0))))

    def _on_scrub_hover(self, pos_ms: int, global_anchor: QPoint) -> None:
        if self.current_media is None or self._duration_ms <= 0:
            return
        self._hover_state = (pos_ms, global_anchor)
        text = self._hover_preview_for_ms(pos_ms)
        is_video = self.render_view.has_video()
        pm: QPixmap | None = None

        if is_video:
            step = self._thumb_bucket_step()
            bucket = (max(0, pos_ms) // 1000 // step) * step
            key = (str(self.current_media), step, bucket)
            pm = self._thumb_cache.get(key)
            if pm is not None:
                self._thumb_cache.move_to_end(key)
            else:
                for delta in (-step, step, -2 * step, 2 * step):
                    cand = self._thumb_cache.get((str(self.current_media), step, bucket + delta))
                    if cand is not None:
                        pm = cand
                        break
                self._pending_thumb_req = (str(self.current_media), bucket, float(bucket))
                self._thumb_debounce_timer.start()

        self.scrub_popup.show_preview(global_anchor, text, pm, is_video)

    def _dispatch_thumb_request(self) -> None:
        req = self._pending_thumb_req
        self._pending_thumb_req = None
        if req is not None:
            if not self._thumb_worker.isRunning():
                self._thumb_worker.start()
            self._thumb_worker.request(*req)

    def _on_scrub_leave(self) -> None:
        self._thumb_debounce_timer.stop()
        self._pending_thumb_req = None
        self._hover_state = None
        self.scrub_popup.hide()

    def _on_thumb_ready(self, media_str: str, bucket: int, jpeg_bytes: bytes) -> None:
        if self.current_media is None or str(self.current_media) != media_str:
            return
        pm = QPixmap()
        if not pm.loadFromData(jpeg_bytes, "JPEG"):
            return
        step = self._thumb_bucket_step()
        key = (media_str, step, bucket)
        self._thumb_cache[key] = pm
        self._thumb_cache.move_to_end(key)
        while len(self._thumb_cache) > 48:
            self._thumb_cache.popitem(last=False)

        if self._hover_state is not None and self.scrub_popup.isVisible():
            pos_ms, anchor = self._hover_state
            cur_bucket = (max(0, pos_ms) // 1000 // step) * step
            if abs(cur_bucket - bucket) <= step:
                self.scrub_popup.show_preview(
                    anchor, self._hover_preview_for_ms(pos_ms), pm, True
                )

    def _event_matches_action(self, event: QKeyEvent, action: str) -> bool:
        target = self._hotkey_seqs.get(action)
        if target is None:
            return False
        for s in event_to_keyseqs(event):
            if s.matches(target) == QKeySequence.SequenceMatch.ExactMatch:
                return True
        return False

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if obj is getattr(self, "time_label", None) and event.type() == QEvent.Type.MouseButtonPress:
            if event.button() == Qt.MouseButton.LeftButton and self.current_media is not None:
                self._show_remaining_time = not self._show_remaining_time
                self.settings.setValue("show_remaining_time", self._show_remaining_time)
                self._last_time_text = ""
                self._update_time_label(self.current_pos_ms(), self._duration_ms)
                return True
        if obj is getattr(self, "inline_editor", None) and event.type() == QEvent.Type.KeyPress:
            key = event.key()
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not (event.modifiers() & Qt.KeyboardModifier.ShiftModifier):
                self._commit_inline_edit()
                return True
            if key == Qt.Key.Key_Escape:
                self._cancel_inline_edit()
                return True
        elif obj is getattr(self, "transcript_filter", None) and event.type() == QEvent.Type.KeyPress:
            if event.key() == Qt.Key.Key_Escape:
                self.transcript_filter.clearFocus()
                self.setFocus()
                return True
            if event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier):
                if self._event_matches_action(event, "filter_transcript"):
                    self.transcript_filter.selectAll()
                    return True
                if self._event_matches_action(event, "open_settings"):
                    self.open_settings_dialog()
                    return True
                if self._event_matches_action(event, "open_file"):
                    self._open_dialog()
                    return True
        return super().eventFilter(obj, event)

    def _edit_current_cue(self) -> None:
        row = self.transcript_list.currentRow()
        if 0 <= row < len(self.cues):
            item = self.transcript_list.item(row)
            if item is not None:
                self._begin_inline_edit(item)

    def _on_transcript_menu(self, pos) -> None:
        item = self.transcript_list.itemAt(pos)
        menu = QMenu(self.transcript_list)
        act_edit = menu.addAction("Edit Cue Text (F2)") if item is not None else None
        act_jump = menu.addAction("Jump to Timestamp") if item is not None else None
        if item is not None:
            menu.addSeparator()
        act_undo = menu.addAction(f"Undo Edit (Ctrl+Z) [{len(self._edit_undo_stack)}]")
        act_undo.setEnabled(bool(self._edit_undo_stack))
        act_redo = menu.addAction(f"Redo Edit (Ctrl+Shift+Z) [{len(self._edit_redo_stack)}]")
        act_redo.setEnabled(bool(self._edit_redo_stack))
        act_reembed = None
        if self.current_media is not None and self.current_media.suffix.lower() in VIDEO_EXTS and self.cues:
            menu.addSeparator()
            act_reembed = menu.addAction("Re-embed Edited SRT into Video")

        chosen = menu.exec(self.transcript_list.mapToGlobal(pos))
        if chosen is None:
            return
        if chosen is act_edit and item is not None:
            self._begin_inline_edit(item)
        elif chosen is act_jump and item is not None:
            self._on_transcript_click(item)
        elif chosen is act_undo:
            self._undo_inline_edit()
        elif chosen is act_redo:
            self._redo_inline_edit()
        elif chosen is act_reembed:
            self._reembed_current_srt()

    def _reembed_current_srt(self) -> None:
        if self.current_media is None or not self.cues:
            return
        media = self.current_media
        cues_copy = [Cue(c.start_ms, c.end_ms, c.text) for c in self.cues]
        self._show_hud("Re-embedding SRT...")

        def _worker() -> None:
            try:
                mode = "same_or_fallback" if self._srt_export_mode == "none" else self._srt_export_mode
                _srt, emb = export_subtitles_and_embed(media, cues_copy, srt_mode=mode, embed_mode="embed_suffix", fallback_dir=self._subtitled_dir)
                out_name = emb.name if emb else (_srt.name if _srt else media.name)
                self._reembed_done.emit(str(media), out_name, True)
            except Exception as exc:
                self._reembed_done.emit(str(media), str(exc), False)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_reembed_done(self, media_str: str, msg: str, ok: bool) -> None:
        if self._closing or self.current_media is None or str(self.current_media) != media_str:
            return
        if ok:
            self._set_status_detail(f"Embedded SRT into {msg}")
            self._show_hud(f"Embedded: {msg}")
        else:
            self._set_status_detail(f"Embed failed: {msg}")
            self._show_hud("Embed failed")

    def _begin_inline_edit(self, item: QListWidgetItem) -> None:
        row = self.transcript_list.row(item)
        if not (0 <= row < len(self.cues)):
            return
        rect = self.transcript_list.visualItemRect(item)
        if not rect.isValid():
            return
        self._editing_row = row
        top_left = self.transcript_list.mapTo(self.transcript_panel, rect.topLeft())
        lines = max(1, self.cues[row].text.count("\n") + 1)
        ed_h = max(32, rect.height(), min(110, lines * 22 + 12))
        self.inline_editor.setGeometry(top_left.x(), top_left.y(), rect.width(), ed_h)
        self.inline_editor.setPlainText(self.cues[row].text)
        self.inline_editor.setVisible(True)
        self.inline_editor.raise_()
        self.inline_editor.setFocus()
        self.inline_editor.selectAll()

    def _cancel_inline_edit(self) -> None:
        self._editing_row = -1
        self.inline_editor.setVisible(False)
        self.setFocus()

    def _apply_cue_text(self, row: int, text: str) -> None:
        self.cues[row].text = text
        item = self.transcript_list.item(row)
        if item is not None:
            item.setText(self._format_cue_item(self.cues[row]))
            self.transcript_list.setCurrentRow(row)
        self._last_sub_text = ""
        self._transcript_auto_scroll = True
        self._sync_subtitle()
        self._save_cues_to_srt()

    def _commit_inline_edit(self) -> None:
        row = self._editing_row
        raw_text = self.inline_editor.toPlainText().strip()
        self._cancel_inline_edit()
        if not (0 <= row < len(self.cues)) or not raw_text:
            return

        new_text = "\n".join(part.strip() for part in raw_text.splitlines() if part.strip())
        old_text = self.cues[row].text
        if not new_text or new_text == old_text:
            return

        self._edit_undo_stack.append((row, old_text, new_text))
        if len(self._edit_undo_stack) > 100:
            self._edit_undo_stack.pop(0)
        self._edit_redo_stack.clear()
        self._apply_cue_text(row, new_text)

    def _undo_inline_edit(self) -> None:
        if self.inline_editor.isVisible():
            self.inline_editor.undo()
            return
        if self.focusWidget() is self.transcript_filter:
            self.transcript_filter.undo()
            return
        if not self._edit_undo_stack:
            self._show_hud("Nothing to undo")
            return
        row, old_text, new_text = self._edit_undo_stack.pop()
        if not (0 <= row < len(self.cues)):
            return
        self._edit_redo_stack.append((row, old_text, new_text))
        self._apply_cue_text(row, old_text)
        self._show_hud(f"Undid edit (cue #{row + 1})")

    def _redo_inline_edit(self) -> None:
        if self.inline_editor.isVisible():
            self.inline_editor.redo()
            return
        if self.focusWidget() is self.transcript_filter:
            self.transcript_filter.redo()
            return
        if not self._edit_redo_stack:
            self._show_hud("Nothing to redo")
            return
        row, old_text, new_text = self._edit_redo_stack.pop()
        if not (0 <= row < len(self.cues)):
            return
        self._edit_undo_stack.append((row, old_text, new_text))
        self._apply_cue_text(row, new_text)
        self._show_hud(f"Redid edit (cue #{row + 1})")

    def _save_cues_to_srt(self) -> None:
        if not self.cues:
            return
        target = self._srt_path
        if target is None and self.current_media is not None:
            if self._srt_export_mode == "always_fallback":
                target = fallback_subtitled_dir(self._subtitled_dir) / f"{self.current_media.stem}.srt"
            else:
                target = self.current_media.with_suffix(".srt")
        if target is None:
            return
        try:
            write_srt_atomic(target, self.cues)
            self._srt_path = target
            self._set_status_detail(f"Saved edit to {target.name}")
            self._show_hud(f"SRT saved: {target.name}")
            if (
                self._auto_reembed_edits
                and self._video_embed_mode == "embed_suffix"
                and self.current_media is not None
                and self.current_media.suffix.lower() in VIDEO_EXTS
            ):
                self._reembed_debounce_timer.start()
        except OSError:
            if self.current_media is None:
                return
            fb = fallback_subtitled_dir(self._subtitled_dir) / f"{self.current_media.stem}.srt"
            try:
                write_srt_atomic(fb, self.cues)
                self._srt_path = fb
                self._set_status_detail(f"Saved edit to {fb}")
                self._show_hud(f"SRT saved: {fb.name}")
            except OSError as exc:
                self._set_status_detail(f"SRT save failed: {exc}")

    def _set_loop_a_here(self) -> None:
        if self.current_media is None:
            self.btn_loop_a.setChecked(False)
            return
        pos_sec = self.current_pos_ms() / 1000.0
        self._ab_a_sec = pos_sec
        self._ab_b_sec = None
        self.mpv.ab_loop_a = pos_sec
        self.mpv.ab_loop_b = "no"
        self.btn_loop_a.setChecked(True)
        self.btn_loop_b.setChecked(False)
        self.seek_slider.set_ab_loop(int(pos_sec * 1000), None)
        self._show_hud(f"Loop A: {fmt_time(int(pos_sec * 1000))}")

    def _set_loop_b_or_toggle(self) -> None:
        if self.current_media is None:
            self.btn_loop_b.setChecked(False)
            return
        if self._ab_a_sec is not None and self._ab_b_sec is None:
            pos_sec = max(self._ab_a_sec + 0.1, self.current_pos_ms() / 1000.0)
            self._ab_b_sec = pos_sec
            self.mpv.ab_loop_b = pos_sec
            self.btn_loop_b.setChecked(True)
            self.seek_slider.set_ab_loop(int(self._ab_a_sec * 1000), int(pos_sec * 1000))
            self._show_hud(
                f"Loop: {fmt_time(int(self._ab_a_sec * 1000))} – {fmt_time(int(pos_sec * 1000))}"
            )
        else:
            self.toggle_ab_loop()

    def _refresh_media_spec(self) -> None:
        tracks: list[dict] = []
        try:
            tracks = self.mpv.track_list or []
        except Exception:
            tracks = []
        v_track = next((t for t in tracks if t.get("type") == "video" and not t.get("albumart")), None)
        a_track = next((t for t in tracks if t.get("type") == "audio" and t.get("selected")), None)
        if v_track is None:
            v_track = next((t for t in tracks if t.get("type") == "video" and not t.get("albumart")), None)
        if a_track is None:
            a_track = next((t for t in tracks if t.get("type") == "audio"), None)
        parts: list[str] = []
        if v_track is not None:
            w = v_track.get("demux-w") or v_track.get("w")
            h = v_track.get("demux-h") or v_track.get("h")
            codec = str(v_track.get("codec") or "").strip()
            res = f"{w}x{h}" if (w and h) else ""
            v_spec = " ".join(x for x in (res, codec) if x)
            if v_spec:
                parts.append(v_spec)
        if a_track is not None:
            acodec = str(a_track.get("codec") or "").strip()
            if acodec:
                parts.append(f"aud:{acodec}" if v_track is not None else acodec)
        self._media_spec = " / ".join(parts)

    def _refresh_status_bar(self) -> None:
        if self.current_media is None:
            return
        tags: list[str] = []
        if self._media_spec:
            tags.append(self._media_spec)
        if self.render_view.has_video():
            if self._hdr_badge:
                tags.append(self._hdr_badge)
            tags.append(f"hwdec: {self._hwdec_active}" if self._hwdec_active else "hwdec: sw")
        if self._backend_label:
            b_tag = f"{self._backend_label} • {self._util_label}" if self._util_label else self._backend_label
            tags.append(b_tag)
        tag_str = (" [" + " | ".join(tags) + "]") if tags else ""
        if self._status_detail:
            self.status_label.setText(f"{self.current_media.name}{tag_str}  |  {self._status_detail}")
        else:
            self.status_label.setText(f"{self.current_media.name}{tag_str}")

    def _set_status_detail(self, detail: str) -> None:
        self._status_detail = detail
        self._refresh_status_bar()

    def _on_gl_ready(self) -> None:
        if self._pending_load is not None:
            path, force = self._pending_load
            self._pending_load = None
            self.load_media(path, force_transcribe=force)

    def _on_video_detected(self, has_video: bool) -> None:
        self.render_view.set_has_video(has_video)
        if has_video:
            self._clear_waveform()
            self._poll_hwdec()
            self._update_sbs_state()
            self._update_video_aspect_ratio()
            if self._fit_pending:
                self._fit_window_to_current_video()
        else:
            self._video_ar = None
        self._refresh_status_bar()

    def _poll_hwdec(self) -> None:
        if not self.render_view.has_video():
            return
        try:
            cur = str(self.mpv.hwdec_current or "")
        except Exception:
            cur = ""
        active = cur if cur and cur != "no" else ""
        if active != self._hwdec_active:
            self._hwdec_active = active
            if active:
                self._show_hud(f"HWDEC: {active}")
        self._refresh_status_bar()

    def _on_mpv_file_loaded(self) -> None:
        if self._waking_from_hibernate:
            self._waking_from_hibernate = False
            self.render_view.set_hibernated_frame(None)
            try:
                self._paused = bool(self.mpv.pause)
            except Exception:
                pass
            self._refresh_playback_ui()
            self._refresh_status_bar()
            return

        has_vid = False
        try:
            tracks = self.mpv.track_list or []
            has_vid = any(t.get("type") == "video" and not t.get("albumart") for t in tracks)
        except Exception:
            has_vid = self.mpv.video_params is not None
        self.render_view.set_has_video(has_vid)

        self._refresh_media_spec()
        self._refresh_chapters()
        self._hdr_badge = detect_hdr_format(self.mpv) if has_vid else ""
        if has_vid:
            apply_hdr_to_mpv(
                self.mpv,
                self._hdr_mode,
                self._hdr_tone_mapping,
                self._hdr_target_peak,
                hdr_badge=self._hdr_badge,
            )
            self._clear_waveform()
            self._poll_hwdec()
            self._update_sbs_state()
            self._update_video_aspect_ratio()
            if self._fit_pending:
                self._fit_window_to_current_video()
            QTimer.singleShot(350, self._poll_hwdec)
        elif self._show_waveform and self.current_media is not None and not self._waveform_peaks:
            self._video_ar = None
            self._start_waveform(self.current_media)
        else:
            self._video_ar = None

        try:
            self._paused = bool(self.mpv.pause)
        except Exception:
            pass
        self._refresh_playback_ui()
        self._refresh_status_bar()

    def _on_mpv_error(self, msg: str) -> None:
        sys.stderr.write(f"{msg}\n")
        self._set_status_detail(msg)
        if (
            self.current_media is not None
            and not self._hibernated
            and _is_io_read_error(msg)
            and (_is_removable_path(self.current_media) or not self.current_media.exists())
        ):
            self._hibernate_idle(force=True, reason="I/O error / drive disconnected")

    def _stop_waveform_worker(self) -> None:
        if self._wave_worker is None:
            return
        old = self._wave_worker
        self._wave_worker = None
        old.cancel()
        try:
            old.peaks_ready.disconnect()
        except TypeError:
            pass
        if old.isRunning():
            self._retired_wave_workers.append(old)
            old.finished.connect(
                lambda w=old: self._retired_wave_workers.remove(w)
                if w in self._retired_wave_workers
                else None
            )

    def _clear_waveform(self) -> None:
        self._stop_waveform_worker()
        self._waveform_peaks = []
        self.seek_slider.set_waveform_peaks([], self._show_waveform)
        self.render_view.set_waveform_peaks([], self._show_waveform)

    def _start_waveform(self, media_path: Path) -> None:
        self._stop_waveform_worker()
        self._waveform_peaks = []
        worker = WaveformWorker(media_path)
        worker.peaks_ready.connect(lambda peaks, w=worker: self._on_waveform_ready(w, peaks))
        self._wave_worker = worker
        worker.start()

    def _on_waveform_ready(self, worker: WaveformWorker, peaks: list[float]) -> None:
        if self._closing or worker is not self._wave_worker:
            return
        if self.current_media != worker.media_path or self.render_view.has_video():
            return
        self._waveform_peaks = peaks
        self.seek_slider.set_waveform_peaks(peaks, self._show_waveform)
        self.render_view.set_waveform_peaks(peaks, self._show_waveform)

    def _hover_preview_for_ms(self, pos_ms: int) -> str:
        stamp = fmt_time(pos_ms)
        chap_title = ""
        for cms, title in self._chapters:
            if pos_ms >= cms:
                chap_title = title
            else:
                break
        header = f"{stamp}  •  {chap_title}" if chap_title else stamp
        if not self.cues:
            return header
        t = pos_ms + self.sub_offset_ms
        idx = bisect.bisect_right(self.cue_starts, t) - 1
        while idx >= 0 and (t - self.cues[idx].start_ms) <= self.max_cue_dur:
            if self.cues[idx].start_ms <= t <= self.cues[idx].end_ms:
                line = " ".join(self.cues[idx].text.splitlines())
                if len(line) > 72:
                    line = line[:69] + "..."
                return f"{header} — {line}"
            idx -= 1
        return header

    def _copy_active_subtitle(self) -> None:
        if self.inline_editor.isVisible():
            self.inline_editor.copy()
            return
        if self.focusWidget() is self.transcript_filter:
            self.transcript_filter.copy()
            return
        sub = self.render_view.active_subtitle()
        if not sub:
            self._show_hud("No active subtitle to copy")
            return
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(sub)
            self._show_hud("Copied subtitle")

    def reveal_current_file(self) -> None:
        if self.current_media is None or not self.current_media.exists():
            self._show_hud("No media file to reveal")
            return
        target = str(self.current_media.resolve())
        uri = QUrl.fromLocalFile(target).toString()
        launched = False
        if sys.platform == "win32":
            try:
                subprocess.Popen(["explorer", f"/select,{target}"])
                launched = True
            except OSError:
                launched = False
        if not launched and shutil.which("dolphin"):
            try:
                subprocess.Popen(["dolphin", "--select", target], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                launched = True
            except OSError:
                launched = False
        if not launched and shutil.which("dbus-send"):
            try:
                res = subprocess.run(
                    [
                        "dbus-send",
                        "--session",
                        "--dest=org.freedesktop.FileManager1",
                        "--type=method_call",
                        "/org/freedesktop/FileManager1",
                        "org.freedesktop.FileManager1.ShowItems",
                        f"array:string:{uri}",
                        "string:",
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=2.0,
                )
                launched = res.returncode == 0
            except (OSError, subprocess.SubprocessError):
                launched = False
        if not launched and shutil.which("xdg-open"):
            try:
                subprocess.Popen(["xdg-open", str(self.current_media.parent)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                launched = True
            except OSError:
                launched = False
        self._show_hud("Opened file location" if launched else "Could not open file manager")

    def _clear_ab_loop(self, announce: bool = False) -> None:
        self._ab_a_sec = None
        self._ab_b_sec = None
        self.btn_loop_a.setChecked(False)
        self.btn_loop_b.setChecked(False)
        self.seek_slider.set_ab_loop(None, None)
        try:
            self.mpv.ab_loop_a = "no"
            self.mpv.ab_loop_b = "no"
        except Exception:
            pass
        if announce:
            self._show_hud("Loop: OFF")

    def current_pos_ms(self, *, exact: bool = False) -> int:
        if self._closing:
            return 0
        if self._hibernated:
            return self._hibernated_pos_ms
        if not exact and self._pos_cache_valid:
            return self._cached_pos_ms
        try:
            pos = self.mpv.time_pos
        except mpv.ShutdownError:
            return 0
        return max(0, int(round(pos * 1000))) if pos is not None else 0

    def is_actively_playing(self) -> bool:
        return self.current_media is not None and not self._paused and not self._eof

    def _on_hwdec_changed(self, hwdec: str) -> None:
        if self._closing:
            return
        active = hwdec if hwdec and hwdec != "no" else ""
        if active != self._hwdec_active:
            self._hwdec_active = active
            if active:
                self._show_hud(f"HWDEC: {active}")
        self._refresh_status_bar()

    def _on_pause_changed(self, paused: bool) -> None:
        if self._closing:
            return
        self._paused = paused
        self._refresh_playback_ui()

    def _on_eof_changed(self, eof: bool) -> None:
        if self._closing:
            return
        self._eof = eof
        self._refresh_playback_ui()

    def _refresh_playback_ui(self) -> None:
        if self._closing:
            return
        playing = self.is_actively_playing()
        if playing:
            self.btn_play.setIcon(theme_icon("media-playback-pause", QStyle.StandardPixmap.SP_MediaPause))
            self.btn_play.setToolTip("Pause (Space)")
        else:
            self.btn_play.setIcon(theme_icon("media-playback-start", QStyle.StandardPixmap.SP_MediaPlay))
            self.btn_play.setToolTip("Play (Space)")

        if playing and not self.sync_timer.isActive():
            self.sync_timer.start()
        elif not playing and self.sync_timer.isActive():
            self.sync_timer.stop()

        self._sync_subtitle()
        self._update_keep_above()
        self._emit_mpris({"PlaybackStatus": self.mpris_playback_status()})
        self._schedule_hibernate_check()

    def _schedule_hibernate_check(self) -> None:
        if self._closing or not hasattr(self, "_hibernate_timer"):
            return
        if (
            self.current_media is not None
            and not self._hibernated
            and not self.is_actively_playing()
            and (self.isMinimized() or not self.isActiveWindow())
            and self._worker is None
            and self._wave_worker is None
        ):
            open_players = sum(
                1 for w in QApplication.topLevelWidgets() if isinstance(w, SrtMpvPlayer) and not w._closing
            )
            delay_ms = 10_000 if open_players >= 4 else 30_000
            if open_players >= 4 and self._thumb_cache:
                self._thumb_cache.clear()
            if not self._hibernate_timer.isActive() or self._hibernate_timer.interval() != delay_ms:
                self._hibernate_timer.start(delay_ms)
        else:
            self._hibernate_timer.stop()

    def _check_removable_media(self) -> None:
        if self._closing or self._hibernated or self.current_media is None:
            self._removable_watch_timer.stop()
            return
        if not _is_removable_path(self.current_media):
            self._removable_watch_timer.stop()
            return
        try:
            exists = self.current_media.exists()
        except OSError:
            exists = False
        if not exists:
            self._hibernate_idle(force=True, reason="drive disconnected")

    @pyqtSlot(bool)
    def _on_prepare_for_sleep(self, going_to_sleep: bool) -> None:
        if not going_to_sleep or self._closing or self._hibernated or self.current_media is None:
            return
        if not self.is_actively_playing() or _is_removable_path(self.current_media):
            self._hibernate_idle(force=True, reason="system sleep")

    def _hibernate_idle(self, *, force: bool = False, reason: str = "") -> None:
        if self._closing or self._hibernated or self.current_media is None:
            return
        if not force and (
            self.is_actively_playing()
            or (self.isActiveWindow() and not self.isMinimized())
            or self._worker is not None
            or self._wave_worker is not None
        ):
            return
        self._hibernate_timer.stop()
        self._removable_watch_timer.stop()
        self._hibernated_pos_ms = self.current_pos_ms(exact=True)
        if self.render_view.has_video() and self.render_view.is_gl_ready():
            try:
                img = self.render_view.grabFramebuffer()
                if not img.isNull():
                    if img.width() > 1280 or img.height() > 720:
                        img = img.scaled(
                            1280,
                            720,
                            Qt.AspectRatioMode.KeepAspectRatio,
                            Qt.TransformationMode.SmoothTransformation,
                        )
                    self.render_view.set_hibernated_frame(QPixmap.fromImage(img))
            except Exception:
                pass
        self._thumb_cache.clear()
        self._hibernated = True
        self._paused = True
        try:
            self.mpv.command("stop")
        except Exception:
            pass
        if reason:
            self._set_status_detail(f"Hibernated ({reason}) — FD released")
            self._show_hud(f"Hibernated: {reason}")
        _release_os_memory()

    def _wake_from_hibernate(self, play: bool = False, seek_ms: int | None = None) -> bool:
        if not self._hibernated or self.current_media is None:
            return False
        try:
            exists = self.current_media.exists()
        except OSError:
            exists = False
        if not exists:
            self._show_hud("Media unavailable (drive disconnected?)")
            self._set_status_detail("Media unavailable — reconnect drive to resume")
            return False
        target_ms = seek_ms if seek_ms is not None else self._hibernated_pos_ms
        if self._duration_ms > 0:
            target_ms = max(0, min(self._duration_ms, target_ms))
        else:
            target_ms = max(0, target_ms)
        self._hibernated = False
        self._waking_from_hibernate = True
        self._hibernate_timer.stop()
        try:
            self.mpv.pause = not play
            self.mpv.speed = self._playback_rate
            self.mpv.volume = self._volume * 100.0
            self.mpv.mute = self._muted
            self.mpv.start = f"{target_ms / 1000.0:.3f}"
            self.mpv.command("loadfile", str(self.current_media), "replace")
            self.mpv.start = "none"
        except Exception:
            self._waking_from_hibernate = False
            self.render_view.set_hibernated_frame(None)
            return False
        if _is_removable_path(self.current_media):
            self._removable_watch_timer.start()
        self._paused = not play
        self._eof = False
        self._refresh_playback_ui()
        return True

    def _ensure_transcript_expanded(self) -> None:
        total = sum(self.splitter.sizes())
        if total < 200:
            total = max(self.width(), 960)
        sizes = self.splitter.sizes()
        sidebar_w = sizes[1] if len(sizes) == 2 else 0
        min_sidebar = max(280, min(420, int(total * 0.28)))
        if sidebar_w < 80:
            player_w = max(420, total - min_sidebar)
            self.splitter.setSizes([player_w, min_sidebar])

    def _on_transcript_toggled(self, checked: bool) -> None:
        if self.render_view.is_sbs_active():
            self.btn_transcript.blockSignals(True)
            self.btn_transcript.setChecked(False)
            self.btn_transcript.blockSignals(False)
            return
        if not checked:
            self._cancel_inline_edit()
        if checked and self._minimal_view and not self.isFullScreen():
            self._minimal_view = False
            self.settings.setValue("minimal_view", False)
            self._pre_fs_sidebar = True
            self._apply_minimal_view()
            self._ensure_transcript_expanded()
            self._show_hud("View: Normal")
            return
        self.transcript_panel.setVisible(checked)
        if checked:
            self._ensure_transcript_expanded()
        if not self.isFullScreen():
            self._pre_fs_sidebar = checked
            self._schedule_aspect_snap()

    def _focus_transcript_filter(self) -> None:
        if not self.transcript_panel.isVisible():
            self.btn_transcript.setChecked(True)
        self.transcript_filter.setFocus()
        self.transcript_filter.selectAll()

    def toggle_minimal_view(self) -> None:
        self._minimal_view = not self._minimal_view
        self.settings.setValue("minimal_view", self._minimal_view)
        if not self.isFullScreen():
            if self._minimal_view:
                self._pre_fs_sidebar = self.transcript_panel.isVisible()
            self._apply_minimal_view()
        hk = self._hotkey_label("minimal_view")
        self._show_hud(f"View: Minimal ({hk} or right-click to restore)" if self._minimal_view else "View: Normal")

    def _sync_chrome_visibility(self) -> None:
        """Unified chrome controller: 3D SBS canvas HUD takes precedence over Qt bars."""
        sbs = self.render_view.is_sbs_active()
        is_fs = self.isFullScreen()
        hide_chrome = sbs or is_fs or self._minimal_view
        if hide_chrome:
            self._cancel_inline_edit()
            self.scrub_popup.hide()
            self.top_bar.setVisible(False)
            self.controls_bar.setVisible(False)
            self.btn_transcript.blockSignals(True)
            self.btn_transcript.setChecked(False)
            self.btn_transcript.blockSignals(False)
            self.transcript_panel.setVisible(False)
            self.player_layout.setContentsMargins(0, 0, 0, 0)
            self.player_layout.setSpacing(0)
        else:
            self.player_layout.setContentsMargins(2, 2, 2, 2)
            self.player_layout.setSpacing(2)
            self.top_bar.setVisible(self._show_status_bar)
            self.controls_bar.setVisible(True)
            self.btn_transcript.blockSignals(True)
            self.btn_transcript.setChecked(self._pre_fs_sidebar)
            self.btn_transcript.blockSignals(False)
            self.top_bar.setVisible(self._show_status_bar)
        self.transcript_panel.setVisible(self._pre_fs_sidebar)
        self.render_view.update_sbs_hud_state(is_fullscreen=is_fs)
        self.render_view.refresh_overlay()

    def _apply_minimal_view(self) -> None:
        self._sync_chrome_visibility()
        if not self.isFullScreen():
            self._schedule_aspect_snap()

    def toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        etype = event.type()
        if etype == QEvent.Type.WindowStateChange:
            self._apply_fullscreen_chrome(self.isFullScreen())
            if self.isMinimized():
                self._thumb_cache.clear()
            self._schedule_hibernate_check()
        elif etype == QEvent.Type.ActivationChange:
            self._schedule_hibernate_check()

    def _apply_fullscreen_chrome(self, is_fs: bool) -> None:
        if not hasattr(self, "_fs_hide_timer"):
            return
        if is_fs:
            if not self.render_view.is_sbs_active():
                self._pre_fs_sidebar = self.transcript_panel.isVisible()
            self.controls_bar.layout().setContentsMargins(12, 4, 12, 8)
            self._sync_chrome_visibility()
            if not self.render_view.is_sbs_active():
                self._fs_hide_timer.start()
        else:
            self._fs_hide_timer.stop()
            if not self.render_view.is_sbs_active():
                self.render_view.unsetCursor()
            self.controls_bar.layout().setContentsMargins(0, 2, 0, 0)
            self._sync_chrome_visibility()
        self._update_keep_above()
        self.render_view.refresh_overlay()

    def _on_fs_pointer_moved(self, y: int, view_h: int) -> None:
        if self.render_view.is_sbs_active():
            return
        is_fs = self.isFullScreen()
        if not is_fs and not self._minimal_view:
            return
        if is_fs:
            self.render_view.unsetCursor()
            if view_h > 0 and y >= view_h - 90:
                self.controls_bar.setVisible(True)
            self._fs_hide_timer.start()
        elif self._minimal_view and view_h > 0 and y >= view_h - 90:
            self.controls_bar.setVisible(True)
            self._minimal_hide_timer.start()

    def _on_fs_hide_timeout(self) -> None:
        if not self.isFullScreen() or self.render_view.is_sbs_active():
            return
        if (
            self._dragging_slider
            or self.controls_bar.underMouse()
            or self.transcript_panel.underMouse()
            or self.rate_combo.view().isVisible()
            or QApplication.activePopupWidget() is not None
        ):
            self._fs_hide_timer.start()
            return
        self.scrub_popup.hide()
        self.controls_bar.setVisible(False)
        self.top_bar.setVisible(False)
        self.render_view.setCursor(Qt.CursorShape.BlankCursor)

    def _on_minimal_hide_timeout(self) -> None:
        if self.isFullScreen() or not self._minimal_view or self.render_view.is_sbs_active():
            return
        if (
            self._dragging_slider
            or self.controls_bar.underMouse()
            or self.transcript_panel.underMouse()
            or self.rate_combo.view().isVisible()
            or QApplication.activePopupWidget() is not None
        ):
            self._minimal_hide_timer.start()
            return
        self.scrub_popup.hide()
        self.controls_bar.setVisible(False)
        self.top_bar.setVisible(False)

    def toggle_subtitles(self) -> None:
        self._show_subtitles = not self._show_subtitles
        if self._embedded_sub_active:
            self.mpv.sub_visibility = self._show_subtitles
            self.render_view.set_show_subtitles(False)
        else:
            self.render_view.set_show_subtitles(self._show_subtitles)
        self.render_view.update_sbs_hud_state(show_subs=self._show_subtitles)
        self._show_hud("Subtitles: ON" if self._show_subtitles else "Subtitles: OFF")

    def select_audio_track(self, track_id: int | str) -> None:
        try:
            self.mpv.aid = track_id
            self._show_hud("Audio: Off" if track_id == "no" else f"Audio Track #{track_id}")
        except Exception as exc:
            self._show_hud(f"Audio track error: {exc}")

    def select_embedded_sub(self, track_id: int | str) -> None:
        try:
            self.mpv.sid = track_id
            self._embedded_sub_active = track_id != "no"
            self.mpv.sub_visibility = self._show_subtitles
            self.render_view.set_show_subtitles(self._show_subtitles and not self._embedded_sub_active)
            self._show_hud("Subtitles: SRT / Whisper" if track_id == "no" else f"Embedded Sub #{track_id}")
        except Exception as exc:
            self._show_hud(f"Subtitle track error: {exc}")

    def toggle_mute(self) -> None:
        self._muted = not self._muted
        self.mpv.mute = self._muted
        self.vol_slider.setMuted(self._muted)
        self.btn_mute.setIcon(
            theme_icon(
                "audio-volume-muted" if self._muted else "audio-volume-high",
                QStyle.StandardPixmap.SP_MediaVolumeMuted if self._muted else QStyle.StandardPixmap.SP_MediaVolume,
            )
        )
        self._show_hud("Muted" if self._muted else f"Vol: {int(round(self._volume * 100))}%")
        self._emit_mpris({"Volume": 0.0 if self._muted else self._volume})

    def toggle_auto_transcribe(self) -> None:
        self._auto_transcribe = not self._auto_transcribe
        self.settings.setValue("auto_transcribe", self._auto_transcribe)
        self._show_hud("Auto-Transcribe: ON" if self._auto_transcribe else "Auto-Transcribe: OFF")

    def set_sbs_mode(self, mode: str) -> None:
        if mode not in ("auto", "force", "off"):
            return
        self._sbs_mode = mode
        self.settings.setValue("sbs_mode", self._sbs_mode)
        self._update_sbs_state()
        label = {"auto": "Auto", "force": "Dual-Eye", "off": "Off"}[mode]
        self._show_hud(f"3D SBS Subs: {label}")

    def set_sbs_depth_px(self, px: int) -> None:
        self._sbs_depth_px = max(-48, min(48, int(px)))
        self.settings.setValue("sbs_depth_px", self._sbs_depth_px)
        self.render_view.set_sbs_depth_px(self._sbs_depth_px)
        self.render_view.update_sbs_hud_state(sbs_depth_px=self._sbs_depth_px)
        self._show_hud(f"3D SBS Depth: {self._sbs_depth_px:+d}px")

    def _update_sbs_state(self) -> None:
        if self._sbs_mode == "force":
            active = True
        elif self._sbs_mode == "off":
            active = False
        else:
            try:
                vp = self.mpv.video_params
            except Exception:
                vp = None
            active = detect_sbs_video(self.current_media, vp)
        was_active = self.render_view.is_sbs_active()
        self.render_view.set_sbs_active(active)
        self.render_view.update_sbs_hud_state(
            pos_ms=self.current_pos_ms(),
            duration_ms=self._duration_ms,
            paused=self._paused,
            rate=self._playback_rate,
            show_subs=self._show_subtitles,
            font_px=self._sub_font_px,
            sbs_mode=self._sbs_mode,
            sbs_depth_px=self._sbs_depth_px,
            is_fullscreen=self.isFullScreen(),
        )
        if active != was_active:
            self._sync_chrome_visibility()
            if active:
                self._show_hud("3D SBS HUD active — move mouse, right-click, or press C")

    def _video_display_size(self) -> tuple[float, float] | None:
        try:
            vp = self.mpv.video_params
        except Exception:
            vp = None
        if not isinstance(vp, dict):
            return None
        vw = vp.get("dw") or vp.get("w")
        vh = vp.get("dh") or vp.get("h")
        if not vw or not vh:
            return None
        vw_f = float(vw)
        vh_f = float(vh)
        try:
            rotate = int(vp.get("rotate") or 0) % 360
        except (TypeError, ValueError):
            rotate = 0
        if rotate in (90, 270):
            vw_f, vh_f = vh_f, vw_f
        if vw_f <= 0 or vh_f <= 0:
            return None
        return (vw_f, vh_f)

    def _update_video_aspect_ratio(self) -> None:
        dims = self._video_display_size()
        self._video_ar = (dims[0] / dims[1]) if dims is not None else None

    def _schedule_aspect_snap(self) -> None:
        if (
            self._closing
            or self._resizing_for_aspect
            or not self._fit_window_to_video
            or self.isFullScreen()
            or self.isMaximized()
            or self._video_ar is None
            or not self.render_view.has_video()
        ):
            return
        self._aspect_resize_timer.start()

    def _chrome_size(self) -> tuple[int, int, int, int]:
        m = self.player_layout.contentsMargins()
        spacing = max(0, self.player_layout.spacing())
        player_chrome_w = m.left() + m.right()
        sidebar_visible = not self.transcript_panel.isHidden()
        if sidebar_visible:
            sidebar_w = self.transcript_panel.width()
            if sidebar_w < 80 or sidebar_w == 640:
                sizes = self.splitter.sizes()
                sidebar_w = sizes[1] if len(sizes) == 2 and sizes[1] >= 80 else 340
            handle_w = self.splitter.handleWidth()
        else:
            sidebar_w = 0
            handle_w = 0
        chrome_w = player_chrome_w + sidebar_w + handle_w

        top_vis = not self.top_bar.isHidden()
        ctrl_vis = not self.controls_bar.isHidden()
        top_h = self.top_bar.sizeHint().height() if top_vis else 0
        ctrl_h = self.controls_bar.sizeHint().height() if ctrl_vis else 0
        visible_rows = 1 + (1 if top_vis else 0) + (1 if ctrl_vis else 0)
        chrome_h = m.top() + m.bottom() + top_h + ctrl_h + spacing * (visible_rows - 1)
        return (chrome_w, chrome_h, player_chrome_w, sidebar_w)

    def _apply_viewport_size(self, target_vw: int, target_vh: int, center: bool = False) -> None:
        screen = self.screen() or (self.windowHandle().screen() if self.windowHandle() else None)
        if screen is None:
            return
        avail = screen.availableGeometry()
        self._aspect_resize_timer.stop()
        self.player_layout.activate()
        chrome_w, chrome_h, player_chrome_w, sidebar_w = self._chrome_size()
        sidebar_visible = self.transcript_panel.isVisible()

        # Clamp proportionally so the viewport keeps the exact video aspect ratio.
        max_vw = max(160, avail.width() - chrome_w)
        max_vh = max(120, avail.height() - chrome_h)
        ar = target_vw / float(max(1, target_vh))
        scale = min(1.0, max_vw / float(max(1, target_vw)), max_vh / float(max(1, target_vh)))
        vw = max(160, int(round(target_vw * scale)))
        vh = max(120, int(round(target_vh * scale)))
        # Respect the window's actual minimum width/height while keeping aspect ratio.
        min_vw = max(160, self.minimumSizeHint().width() - chrome_w)
        min_vh = max(120, self.render_view.minimumHeight())
        if vw < min_vw:
            vw = min(max_vw, min_vw)
            vh = min(max_vh, max(min_vh, int(round(vw / ar))))
        elif vh < min_vh:
            vh = min(max_vh, min_vh)
            vw = min(max_vw, max(min_vw, int(round(vh * ar))))
        target_w = min(avail.width(), vw + chrome_w)
        target_h = min(avail.height(), vh + chrome_h)

        if abs(target_w - self.width()) <= 2 and abs(target_h - self.height()) <= 2:
            return

        self._resizing_for_aspect = True
        self._last_programmatic_resize = (target_w, target_h)
        try:
            self.resize(target_w, target_h)
            if sidebar_visible:
                self.splitter.setSizes([vw + player_chrome_w, sidebar_w])
            if center:
                x = avail.x() + max(0, (avail.width() - target_w) // 2)
                y = avail.y() + max(0, (avail.height() - target_h) // 2)
                self.move(x, y)
        finally:
            self._resizing_for_aspect = False

    def _verify_initial_fit(self) -> None:
        target = self._initial_fit_target
        self._initial_fit_target = None
        if (
            target is None
            or self._closing
            or not self._fit_window_to_video
            or self.isFullScreen()
            or self.isMaximized()
            or not self.render_view.has_video()
        ):
            return
        self._apply_viewport_size(target[0], target[1], center=False)

    def _fit_window_to_current_video(self) -> None:
        if not self._fit_window_to_video or self.isFullScreen() or self.isMaximized():
            self._fit_pending = False
            return
        dims = self._video_display_size()
        if dims is None:
            return
        vw, vh = dims
        self._video_ar = vw / vh
        self._video_zoom_pct = 100
        self._fit_pending = False
        target_vw = int(round(vw))
        target_vh = int(round(vh))
        self._initial_fit_target = (target_vw, target_vh)
        self._apply_viewport_size(target_vw, target_vh, center=True)
        # Re-apply once after Wayland's initial configure settles if the compositor overrode the size.
        QTimer.singleShot(150, self._verify_initial_fit)

    def set_video_zoom(self, percent: int) -> None:
        pct = int(percent)
        if pct not in VIDEO_ZOOM_PRESETS:
            return
        dims = self._video_display_size()
        if dims is None or not self.render_view.has_video():
            self._show_hud("No video loaded")
            return
        if self.isFullScreen() or self.isMaximized():
            self._show_hud(f"Zoom: {pct}% (exit fullscreen/maximized to resize)")
            return
        self._initial_fit_target = None
        self._video_zoom_pct = pct
        vw, vh = dims
        self._video_ar = vw / vh
        scale = pct / 100.0
        target_vw = max(160, int(round(vw * scale)))
        target_vh = max(120, int(round(vh * scale)))
        self._apply_viewport_size(target_vw, target_vh, center=False)
        self._show_hud(f"Zoom: {pct}%")

    def _snap_window_to_video_aspect(self) -> None:
        if (
            self._closing
            or self._resizing_for_aspect
            or not self._fit_window_to_video
            or self.isFullScreen()
            or self.isMaximized()
            or self._video_ar is None
            or not self.render_view.has_video()
        ):
            return
        ar = self._video_ar
        cur_vw = max(1, self.render_view.width())
        cur_vh = max(1, self.render_view.height())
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
        if (
            self._closing
            or self._resizing_for_aspect
            or not self._fit_window_to_video
            or self.isFullScreen()
            or self.isMaximized()
            or self._video_ar is None
            or not self.render_view.has_video()
        ):
            return
        old = event.oldSize()
        new = event.size()
        if self._last_programmatic_resize is not None:
            exp_w, exp_h = self._last_programmatic_resize
            if abs(new.width() - exp_w) <= 2 and abs(new.height() - exp_h) <= 2:
                self._last_programmatic_resize = None
                return
            self._last_programmatic_resize = None
        if old.isValid():
            dw = abs(new.width() - old.width())
            dh = abs(new.height() - old.height())
            if dw != dh:
                self._resize_axis_hint = "w" if dw > dh else "h"
        self._aspect_resize_timer.start()

    def _release_transcribe_lock(self) -> None:
        self._transcribe_lock.release()

    def _set_transcribe_bar_style(self, queued: bool) -> None:
        color = "#f59e0b" if queued else "#3b82f6"
        self.transcribe_bar.setStyleSheet(
            "QProgressBar { background: #262626; border: none; border-radius: 1px; }"
            f"QProgressBar::chunk {{ background: {color}; border-radius: 1px; }}"
        )

    def _cancel_queued_transcription(self) -> None:
        self._lock_poll_timer.stop()
        self._queued_transcribe_media = None
        self.transcribe_bar.setVisible(False)
        self._set_transcribe_bar_style(queued=False)
        self._set_status_detail("Queued transcription cancelled")
        self._show_hud("Cancelled queued transcription")

    def _poll_transcribe_lock(self) -> None:
        if self._closing or self._queued_transcribe_media is None:
            self._lock_poll_timer.stop()
            return
        if self.current_media != self._queued_transcribe_media:
            self._queued_transcribe_media = None
            self._lock_poll_timer.stop()
            return
        if self._transcribe_lock.active_pid() is None:
            media = self._queued_transcribe_media
            self._queued_transcribe_media = None
            self._lock_poll_timer.stop()
            self._start_transcription(media)

    def toggle_keep_on_top(self) -> None:
        self._keep_on_top_playing = not self._keep_on_top_playing
        self._update_keep_above()
        self._show_hud("On Top (Playing): ON" if self._keep_on_top_playing else "On Top (Playing): OFF")

    def toggle_burn_subs(self) -> None:
        self._burn_subs_screenshot = not self._burn_subs_screenshot
        self._show_hud("Burn Subs in Shot: ON" if self._burn_subs_screenshot else "Burn Subs in Shot: OFF")

    def toggle_copy_clip(self) -> None:
        self._copy_screenshot_clipboard = not self._copy_screenshot_clipboard
        self._show_hud(
            "Copy Shot to Clipboard: ON" if self._copy_screenshot_clipboard else "Copy Shot to Clipboard: OFF"
        )

    def toggle_status_bar(self) -> None:
        self._show_status_bar = not self._show_status_bar
        self.settings.setValue("show_status_bar", self._show_status_bar)
        self._sync_chrome_visibility()
        if not self.isFullScreen():
            self._schedule_aspect_snap()
        self._show_hud("Status Bar: ON" if self._show_status_bar else "Status Bar: OFF")

    def toggle_stats_overlay(self) -> None:
        self._show_stats_overlay = not self._show_stats_overlay
        if self._show_stats_overlay:
            self._refresh_stats_overlay()
            self._stats_timer.start()
        else:
            self._stats_timer.stop()
            self.render_view.set_stats_text("")

    def _refresh_stats_overlay(self) -> None:
        if self._closing or not self._show_stats_overlay:
            return
        if self.current_media is None:
            self.render_view.set_stats_text("No media loaded")
            return
        lines: list[str] = [f"File: {self.current_media.name}"]
        if self._hibernated:
            lines.append(f"State: Hibernated @ {fmt_time(self._hibernated_pos_ms)}")
        else:
            try:
                vp = self.mpv.video_params or {}
                vcodec = str(getattr(self.mpv, "video_codec", None) or "").strip()
                w = vp.get("w")
                h = vp.get("h")
                pix = vp.get("pixelformat") or vp.get("hw-pixelformat") or ""
                if w and h:
                    v_line = f"Video: {w}x{h}"
                    if vcodec:
                        v_line += f"  [{vcodec}]"
                    if pix:
                        v_line += f"  {pix}"
                    lines.append(v_line)
                hw = self._hwdec_active or "sw"
                fps = getattr(self.mpv, "estimated_vf_fps", None) or getattr(self.mpv, "container_fps", None)
                drops = getattr(self.mpv, "frame_drop_count", None)
                vbr = getattr(self.mpv, "video_bitrate", None)
                perf_parts = [f"hwdec: {hw}"]
                if fps:
                    perf_parts.append(f"fps: {float(fps):.2f}")
                if drops is not None:
                    perf_parts.append(f"dropped: {int(drops)}")
                if vbr:
                    perf_parts.append(f"{float(vbr) / 1e6:.2f} Mbps")
                lines.append("Render: " + "  |  ".join(perf_parts))
                acodec = str(getattr(self.mpv, "audio_codec_name", None) or "").strip()
                ap = self.mpv.audio_params or {}
                if acodec or ap:
                    sr = ap.get("samplerate")
                    ch = ap.get("channel-count")
                    a_parts = [p for p in (acodec, f"{sr} Hz" if sr else "", f"{ch}ch" if ch else "") if p]
                    lines.append("Audio: " + "  ".join(a_parts))
            except Exception:
                pass
        if self._hdr_badge:
            lines.append(f"HDR: {self._hdr_badge}  |  mode: {self._hdr_mode}  |  tm: {self._hdr_tone_mapping}  |  peak: {self._hdr_target_peak}")
        shader_cnt = len(self._active_shaders) + len(self._active_custom_shaders)
        if shader_cnt:
            lines.append(f"Shaders: {shader_cnt} active")
        if self._video_rotate_deg or self._video_hflip:
            t_parts = []
            if self._video_rotate_deg:
                t_parts.append(f"rot {self._video_rotate_deg}°")
            if self._video_hflip:
                t_parts.append("hflip")
            lines.append("Transform: " + ", ".join(t_parts))
        if sys.platform.startswith("linux"):
            try:
                pages = int(Path("/proc/self/statm").read_text().split()[1])
                rss_mb = (pages * os.sysconf("SC_PAGE_SIZE")) / (1024 * 1024)
                lines.append(f"Process RSS: {rss_mb:.1f} MiB")
            except Exception:
                pass
        self.render_view.set_stats_text("\n".join(lines))

    def _refresh_chapters(self) -> None:
        chapters: list[tuple[int, str]] = []
        try:
            raw = self.mpv.chapter_list or []
            for i, ch in enumerate(raw):
                t_sec = float(ch.get("time", 0.0) or 0.0)
                title = str(ch.get("title") or f"Chapter {i + 1}").strip()
                chapters.append((max(0, int(round(t_sec * 1000))), title))
        except Exception:
            chapters = []
        self._chapters = chapters
        self.seek_slider.set_chapters(chapters)

    def seek_to_chapter(self, index: int) -> None:
        if not (0 <= index < len(self._chapters)):
            return
        cms, title = self._chapters[index]
        self.seek_to(cms)
        self._show_hud(f"Chapter {index + 1}/{len(self._chapters)}: {title}")

    def jump_chapter(self, delta: int) -> None:
        if not self._chapters:
            self._show_hud("No chapters in file")
            return
        pos = self.current_pos_ms()
        cur_idx = 0
        for i, (cms, _) in enumerate(self._chapters):
            if pos >= cms:
                cur_idx = i
            else:
                break
        if delta < 0 and (pos - self._chapters[cur_idx][0]) > 2500:
            target_idx = cur_idx
        else:
            target_idx = max(0, min(len(self._chapters) - 1, cur_idx + delta))
        self.seek_to_chapter(target_idx)

    def open_sibling_media(self, delta: int) -> None:
        if self.current_media is None:
            return
        parent = self.current_media.parent
        try:
            siblings = sorted(
                (p for p in parent.iterdir() if p.is_file() and p.suffix.lower() in MEDIA_EXTS),
                key=lambda p: _natural_sort_key(p.name),
            )
        except OSError:
            return
        if len(siblings) <= 1:
            self._show_hud("No other media files in folder")
            return
        cur_res = self.current_media.resolve()
        try:
            idx = next(i for i, p in enumerate(siblings) if p.resolve() == cur_res)
        except StopIteration:
            idx = 0
        next_idx = (idx + delta) % len(siblings)
        target = siblings[next_idx]
        self.load_media(target)
        self._show_hud(f"[{next_idx + 1}/{len(siblings)}] {target.name}")

    def rotate_video(self, delta_deg: int) -> None:
        if not self.render_view.has_video():
            return
        if self._hibernated:
            self._wake_from_hibernate(play=False)
        self._video_rotate_deg = (self._video_rotate_deg + delta_deg) % 360
        try:
            self.mpv.video_rotate = self._video_rotate_deg
        except Exception:
            pass
        if self._fit_window_to_video and not self.isFullScreen():
            def _resnap() -> None:
                self._update_video_aspect_ratio()
                self._fit_window_to_current_video()

            QTimer.singleShot(60, _resnap)
        self._show_hud(f"Rotate: {self._video_rotate_deg}°")

    def toggle_video_flip(self) -> None:
        if not self.render_view.has_video():
            return
        if self._hibernated:
            self._wake_from_hibernate(play=False)
        try:
            self.mpv.command("vf", "toggle", "hflip")
            self._video_hflip = not self._video_hflip
            self._show_hud("Flip Horizontal: ON" if self._video_hflip else "Flip Horizontal: OFF")
        except Exception as exc:
            self._show_hud(f"Flip failed: {exc}")

    def reset_video_transform(self) -> None:
        if not self.render_view.has_video():
            return
        self._video_rotate_deg = 0
        try:
            self.mpv.video_rotate = 0
        except Exception:
            pass
        if self._video_hflip:
            try:
                self.mpv.command("vf", "remove", "hflip")
            except Exception:
                pass
            self._video_hflip = False
        self.set_video_zoom(100)
        self._show_hud("Transform: Reset")

    def toggle_loop_file(self) -> None:
        self._loop_file = not self._loop_file
        try:
            self.mpv.loop_file = "inf" if self._loop_file else "no"
        except Exception:
            pass
        self._show_hud("Loop File: ON" if self._loop_file else "Loop File: OFF")

    def open_jump_to_time_dialog(self) -> None:
        if self.current_media is None:
            return
        cur_str = fmt_time(self.current_pos_ms())
        text, ok = QInputDialog.getText(
            self,
            "Jump to Timestamp",
            "Enter timestamp (HH:MM:SS, MM:SS, or seconds):",
            text=cur_str,
        )
        if not ok:
            return
        target_ms = _parse_timestamp_ms(text)
        if target_ms is None:
            self._show_hud("Invalid timestamp")
            return
        self.seek_to(target_ms)
        self._show_hud(f"Jump: {fmt_time(target_ms)}")

    def _load_playback_positions(self) -> dict[str, dict]:
        raw = self.settings.value("playback_positions", "")
        if not raw:
            return {}
        try:
            data = json.loads(str(raw))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_playback_position(self) -> None:
        if not self._resume_playback or self.current_media is None or self._duration_ms <= 15_000:
            return
        pos_ms = self.current_pos_ms(exact=True)
        positions = self._load_playback_positions()
        key = str(self.current_media.resolve())
        if 5_000 <= pos_ms <= int(self._duration_ms * 0.95):
            positions[key] = {"pos_ms": int(pos_ms), "ts": time.time()}
        else:
            positions.pop(key, None)
        if len(positions) > 100:
            ordered = sorted(
                positions.items(),
                key=lambda kv: float(kv[1].get("ts", 0.0)) if isinstance(kv[1], dict) else 0.0,
                reverse=True,
            )[:100]
            positions = dict(ordered)
        try:
            self.settings.setValue("playback_positions", json.dumps(positions))
        except Exception:
            pass

    def toggle_waveform(self) -> None:
        self._show_waveform = not self._show_waveform
        self.seek_slider.set_show_waveform(self._show_waveform)
        self.render_view.set_show_waveform(self._show_waveform)
        if (
            self._show_waveform
            and self.current_media is not None
            and not self.render_view.has_video()
            and not self._waveform_peaks
        ):
            self._start_waveform(self.current_media)
        self._show_hud("Audio Waveform: ON" if self._show_waveform else "Audio Waveform: OFF")

    def toggle_shader(self, shader_id: str) -> None:
        preset = SHADER_PRESET_MAP.get(shader_id)
        if preset is None:
            return
        if shader_id in self._active_shaders:
            self._active_shaders.remove(shader_id)
            state_str = "OFF"
        else:
            if shader_id in MUTUALLY_EXCLUSIVE_SCALERS:
                self._active_shaders.difference_update(MUTUALLY_EXCLUSIVE_SCALERS)
            self._active_shaders.add(shader_id)
            state_str = "ON"
        self.settings.setValue("active_shaders", sorted(self._active_shaders))
        apply_shaders_to_mpv(self.mpv, self._active_shaders, self._active_custom_shaders)
        self.render_view.update()
        self._show_hud(f"Shader: {preset.label} {state_str}")

    def toggle_custom_shader(self, shader_path: str) -> None:
        if shader_path in self._active_custom_shaders:
            self._active_custom_shaders.remove(shader_path)
            state_str = "OFF"
        else:
            if not Path(shader_path).is_file():
                self._show_hud(f"Shader not found: {Path(shader_path).name}")
                return
            self._active_custom_shaders.add(shader_path)
            state_str = "ON"
        self.settings.setValue("active_custom_shaders", sorted(self._active_custom_shaders))
        self.settings.setValue("hdr_mode", self._hdr_mode)
        self.settings.setValue("hdr_tone_mapping", self._hdr_tone_mapping)
        self.settings.setValue("hdr_target_peak", str(self._hdr_target_peak))
        self.settings.setValue("hdr_screenshot_mode", self._hdr_screenshot_mode)
        apply_shaders_to_mpv(self.mpv, self._active_shaders, self._active_custom_shaders)
        self.render_view.update()
        self._show_hud(f"Shader: {Path(shader_path).name} {state_str}")

    def import_custom_shader(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Import mpv GLSL Shader(s)",
            str(Path.home()),
            "mpv GLSL Shaders (*.glsl *.hook);;All Files (*)",
        )
        if not paths:
            return
        added: list[str] = []
        for raw in paths:
            resolved = str(Path(raw).resolve())
            if not Path(resolved).is_file():
                continue
            if resolved not in self._custom_shaders:
                self._custom_shaders.append(resolved)
            self._active_custom_shaders.add(resolved)
            added.append(Path(resolved).name)
        if not added:
            return
        self.settings.setValue("custom_shaders", self._custom_shaders)
        self.settings.setValue("active_custom_shaders", sorted(self._active_custom_shaders))
        self.settings.setValue("hdr_mode", self._hdr_mode)
        self.settings.setValue("hdr_tone_mapping", self._hdr_tone_mapping)
        self.settings.setValue("hdr_target_peak", str(self._hdr_target_peak))
        self.settings.setValue("hdr_screenshot_mode", self._hdr_screenshot_mode)
        apply_shaders_to_mpv(self.mpv, self._active_shaders, self._active_custom_shaders)
        self.render_view.update()
        self._show_hud(f"Shader imported: {', '.join(added)}")

    def set_hdr_mode(self, mode: str) -> None:
        self._hdr_mode = mode if mode in ("auto", "passthrough", "sdr") else "auto"
        self.settings.setValue("hdr_mode", self._hdr_mode)
        apply_hdr_to_mpv(
            self.mpv,
            self._hdr_mode,
            self._hdr_tone_mapping,
            self._hdr_target_peak,
            hdr_badge=self._hdr_badge,
        )
        self.render_view.update()
        label = dict(HDR_MODES).get(self._hdr_mode, self._hdr_mode)
        if self._hdr_mode == "passthrough":
            self._show_hud(f"HDR: {label} (restart for 10-bit surface)")
        else:
            self._show_hud(f"HDR: {label}")

    def set_hdr_tone_mapping(self, curve: str) -> None:
        self._hdr_tone_mapping = curve
        self.settings.setValue("hdr_tone_mapping", self._hdr_tone_mapping)
        apply_hdr_to_mpv(
            self.mpv,
            self._hdr_mode,
            self._hdr_tone_mapping,
            self._hdr_target_peak,
            hdr_badge=self._hdr_badge,
        )
        self.render_view.update()
        self._show_hud(f"Tone-Mapping: {curve}")

    def set_hdr_target_peak(self, peak: object) -> None:
        self._hdr_target_peak = str(peak)
        self.settings.setValue("hdr_target_peak", self._hdr_target_peak)
        apply_hdr_to_mpv(
            self.mpv,
            self._hdr_mode,
            self._hdr_tone_mapping,
            self._hdr_target_peak,
            hdr_badge=self._hdr_badge,
        )
        self.render_view.update()
        self._show_hud(f"Target Peak: {self._hdr_target_peak}" + ("" if self._hdr_target_peak == "auto" else " nits"))

    def set_hdr_screenshot_mode(self, mode: str) -> None:
        self._hdr_screenshot_mode = mode if mode in ("tone_mapped", "native_hdr") else "tone_mapped"
        self.settings.setValue("hdr_screenshot_mode", self._hdr_screenshot_mode)
        label = dict(HDR_SCREENSHOT_MODES).get(self._hdr_screenshot_mode, self._hdr_screenshot_mode)
        self._show_hud(f"HDR Screenshots: {label}")

    def clear_shaders(self) -> None:
        if not self._active_shaders and not self._active_custom_shaders:
            return
        self._active_shaders.clear()
        self._active_custom_shaders.clear()
        self.settings.setValue("active_shaders", [])
        self.settings.setValue("active_custom_shaders", [])
        apply_shaders_to_mpv(self.mpv, self._active_shaders, self._active_custom_shaders)
        self.render_view.update()
        self._show_hud("Shaders: Cleared")

    def _update_keep_above(self) -> None:
        want = self._keep_on_top_playing and self.is_actively_playing() and not self.isFullScreen()
        self._set_keep_above(want)

    def _set_keep_above(self, enabled: bool) -> None:
        if enabled == self._keep_above_active:
            return
        self._keep_above_active = enabled
        if QApplication.platformName() == "wayland":
            threading.Thread(target=kwin_set_keep_above, args=(os.getpid(), enabled), daemon=True).start()
        else:
            was_visible = self.isVisible()
            self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, enabled)
            if was_visible:
                self.show()

    def _copy_image_to_clipboard(self, img: QImage) -> bool:
        if not self._copy_screenshot_clipboard or img.isNull():
            return False
        cb = QApplication.clipboard()
        if cb is None:
            return False
        cb.setImage(img)
        return True

    def _next_screenshot_path(self) -> Path:
        target_dir = self._screenshots_dir.expanduser()
        target_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        out_path = target_dir / f"shot_{stamp}.png"
        n = 1
        while out_path.exists():
            out_path = target_dir / f"shot_{stamp}_{n}.png"
            n += 1
        return out_path

    def save_screenshot(self) -> None:
        if not self.render_view.has_video():
            sub_text = self.render_view.active_subtitle()
            if not sub_text:
                self._show_hud("No active subtitle to capture")
                return
            self.render_view.trigger_flash()
            out_path = self._next_screenshot_path()
            card = render_audio_subtitle_card(sub_text, self.render_view.font(), self.audio_shot_size)
            self._copy_image_to_clipboard(card)

            do_strip = self._strip_png_metadata

            def _save_card(image: QImage, path: Path) -> None:
                ok = image.save(str(path), "PNG")
                if ok and do_strip:
                    strip_png_metadata(path)
                self._screenshot_done.emit(str(path), ok, False)

            threading.Thread(target=_save_card, args=(card, out_path), daemon=True).start()
            return

        if self._hibernated:
            self._wake_from_hibernate(play=False)
            QTimer.singleShot(180, self.save_screenshot)
            return
        self.render_view.trigger_flash()
        out_path = self._next_screenshot_path()

        use_mpv_sub_burn = self._embedded_sub_active and self._burn_subs_screenshot and self._show_subtitles
        active_sub = (
            ""
            if self._embedded_sub_active
            else (self.render_view.active_subtitle() if self._burn_subs_screenshot else "")
        )

        do_strip = self._strip_png_metadata

        def _finalize_file_shot(path: Path) -> None:
            ok = path.is_file()
            if ok and do_strip:
                threading.Thread(target=strip_png_metadata, args=(path,), daemon=True).start()
            self._screenshot_done.emit(str(path), ok, True)

        use_hdr_tonemap_shot = is_hdr_badge(self._hdr_badge) and self._hdr_screenshot_mode == "tone_mapped"
        shot_target = "window" if use_hdr_tonemap_shot else "video"
        try:
            if use_mpv_sub_burn and not use_hdr_tonemap_shot:
                self.mpv.command("screenshot-to-file", str(out_path), "subtitles")
                QTimer.singleShot(80, lambda p=out_path: _finalize_file_shot(p))
            elif not active_sub:
                self.mpv.command("screenshot-to-file", str(out_path), shot_target)
                QTimer.singleShot(80, lambda p=out_path: _finalize_file_shot(p))
            else:
                fd, tmp_name = tempfile.mkstemp(prefix="srt_mpv_shot_", suffix=".png")
                os.close(fd)
                self.mpv.command("screenshot-to-file", tmp_name, shot_target)
                QTimer.singleShot(80, lambda t=tmp_name, o=str(out_path), s=active_sub: self._screenshot_raw_ready.emit(t, o, s))
        except Exception:
            self._screenshot_done.emit(str(out_path), False, False)

    def _burn_and_save_screenshot(self, tmp_path_str: str, out_path_str: str, text: str) -> None:
        tmp_path = Path(tmp_path_str)
        out_path = Path(out_path_str)
        img = QImage(str(tmp_path))
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        if img.isNull():
            self._screenshot_done.emit(str(out_path), False, False)
            return

        burned = burn_subtitle_onto_image(
            img,
            text,
            self.render_view.font(),
            sbs=self.render_view.is_sbs_active(),
            sbs_depth_px=self._sbs_depth_px,
        )
        self._copy_image_to_clipboard(burned)

        do_strip = self._strip_png_metadata

        def _save_worker(image: QImage, path: Path) -> None:
            ok = image.save(str(path), "PNG")
            if ok and do_strip:
                strip_png_metadata(path)
            self._screenshot_done.emit(str(path), ok, False)

        threading.Thread(target=_save_worker, args=(burned, out_path), daemon=True).start()

    def _on_screenshot_done(self, out_path_str: str, ok: bool, load_for_clipboard: bool) -> None:
        if not ok:
            self._show_hud("Screenshot save failed")
            return
        out_path = Path(out_path_str)
        copied = self._copy_screenshot_clipboard
        if load_for_clipboard and self._copy_screenshot_clipboard:
            img = QImage(out_path_str)
            copied = self._copy_image_to_clipboard(img)
        self._show_hud(f"Saved & copied: {out_path.name}" if copied else f"Saved: {out_path.name}")

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if self.inline_editor.isVisible() or self.focusWidget() is self.transcript_filter:
            super().keyPressEvent(event)
            return

        if event.key() == Qt.Key.Key_Escape:
            if self.render_view.close_sbs_menu():
                event.accept()
                return
            if self.isFullScreen():
                self.showNormal()
                event.accept()
                return
            self.close()
            event.accept()
            return

        if event.modifiers() == Qt.KeyboardModifier.NoModifier:
            k = event.key()
            if Qt.Key.Key_0 <= k <= Qt.Key.Key_9 and self.current_media is not None and self._duration_ms > 0:
                digit = k - Qt.Key.Key_0
                target = int(round(self._duration_ms * (digit / 10.0)))
                self.seek_to(target)
                self._show_hud(f"Seek: {digit * 10}% ({fmt_time(target)})")
                event.accept()
                return
            if k == Qt.Key.Key_Home and self.current_media is not None:
                self.seek_to(0)
                self._show_hud("Seek: 00:00")
                event.accept()
                return

        seqs = event_to_keyseqs(event)
        if not seqs:
            super().keyPressEvent(event)
            return

        for act_name, handler in self._hotkey_actions.items():
            target = self._hotkey_seqs.get(act_name)
            if target is None:
                continue
            if any(s.matches(target) == QKeySequence.SequenceMatch.ExactMatch for s in seqs):
                handler()
                event.accept()
                return

        # Convenience aliases when defaults are intact
        if self._hotkeys.get("font_up") == "=" and event.key() == Qt.Key.Key_Plus:
            self._adjust_font_size(2)
            event.accept()
            return
        if self._hotkeys.get("redo_edit") == "Ctrl+Shift+Z" and any(
            s.matches(QKeySequence("Ctrl+Y")) == QKeySequence.SequenceMatch.ExactMatch for s in seqs
        ):
            self._redo_inline_edit()
            event.accept()
            return

        super().keyPressEvent(event)

    def _toggle_fs_controls(self) -> None:
        if self.render_view.is_sbs_active():
            self.render_view.toggle_sbs_hud()
            return
        if not self.isFullScreen():
            return
        show = not self.controls_bar.isVisible()
        self.controls_bar.setVisible(show)
        self.top_bar.setVisible(show)
        if show:
            self._fs_hide_timer.start()

    def _adjust_font_size(self, delta: int) -> None:
        self._sub_font_px = max(14, min(48, self._sub_font_px + delta))
        self.settings.setValue("sub_font_px", self._sub_font_px)
        self.render_view.set_font_px(self._sub_font_px)
        self.render_view.update_sbs_hud_state(font_px=self._sub_font_px)
        self._show_hud(f"Font: {self._sub_font_px}px")

    def _step_playback_rate(self, direction: int) -> None:
        idx = self.rate_combo.currentIndex()
        new_idx = max(0, min(len(PLAYBACK_RATES) - 1, idx + direction))
        self.set_playback_rate(PLAYBACK_RATES[new_idx])

    def set_playback_rate(self, rate: float) -> None:
        clamped = max(PLAYBACK_RATES[0], min(PLAYBACK_RATES[-1], float(rate)))
        if abs(clamped - self._playback_rate) < 1e-3:
            return
        self._playback_rate = clamped
        self.render_view.update_sbs_hud_state(rate=self._playback_rate)
        self.mpv.speed = clamped
        nearest_idx = min(range(len(PLAYBACK_RATES)), key=lambda i: abs(PLAYBACK_RATES[i] - clamped))
        self.rate_combo.blockSignals(True)
        self.rate_combo.setCurrentIndex(nearest_idx)
        self.rate_combo.blockSignals(False)
        self._show_hud(f"Speed: {clamped:g}x")
        self._emit_mpris({"Rate": clamped})

    def _format_cue_item(self, cue: Cue) -> str:
        single_line = " ".join(cue.text.splitlines())
        return f"[{fmt_time(cue.start_ms)}]  {single_line}"

    def _rebuild_transcript(self) -> None:
        self._cancel_inline_edit()
        self.transcript_list.setUpdatesEnabled(False)
        try:
            self.transcript_list.clear()
            self._active_cue_idx = -1
            needle = self.transcript_filter.text().strip().lower()
            for cue in self.cues:
                item = QListWidgetItem(self._format_cue_item(cue))
                self.transcript_list.addItem(item)
                if needle:
                    item.setHidden(needle not in cue.text.lower())
        finally:
            self.transcript_list.setUpdatesEnabled(True)

    def _apply_transcript_filter(self) -> None:
        self._cancel_inline_edit()
        needle = self.transcript_filter.text().strip().lower()
        self.transcript_list.setUpdatesEnabled(False)
        try:
            for i, cue in enumerate(self.cues):
                item = self.transcript_list.item(i)
                if item is not None:
                    item.setHidden(bool(needle) and needle not in cue.text.lower())
        finally:
            self.transcript_list.setUpdatesEnabled(True)

    def _on_transcript_scrolled(self, _value: int) -> None:
        if self._programmatic_scroll:
            return
        if 0 <= self._active_cue_idx < self.transcript_list.count():
            item = self.transcript_list.item(self._active_cue_idx)
            if item is not None:
                rect = self.transcript_list.visualItemRect(item)
                self._transcript_auto_scroll = (
                    rect.isValid() and self.transcript_list.viewport().rect().intersects(rect)
                )
                return
        self._transcript_auto_scroll = False

    def _on_transcript_click(self, item: QListWidgetItem) -> None:
        idx = self.transcript_list.row(item)
        if 0 <= idx < len(self.cues):
            self._transcript_auto_scroll = True
            target_ms = max(0, self.cues[idx].start_ms - self.sub_offset_ms)
            self.seek_to(target_ms)

    def current_track_id(self) -> str:
        if self.current_media is None:
            return "/org/mpris/MediaPlayer2/TrackList/NoTrack"
        return f"/org/mpris/MediaPlayer2/Track/{self._track_seq}"

    def mpris_playback_status(self) -> str:
        if self.current_media is None:
            return "Stopped"
        if self._paused or self._eof:
            return "Paused"
        return "Playing"

    def mpris_metadata(self) -> dict:
        if self.current_media is None:
            return {}
        meta: dict = {
            "xesam:title": self.current_media.stem,
            "xesam:artist": [self.current_media.parent.name],
            "xesam:url": QUrl.fromLocalFile(str(self.current_media)).toString(),
            "mpris:length": max(0, self._duration_ms) * 1000,
        }
        if HAS_QT_DBUS:
            meta["mpris:trackid"] = QDBusObjectPath(self.current_track_id())
        return meta

    def _emit_mpris(self, changed: dict) -> None:
        if self._mpris:
            self._mpris.emit_properties(changed)

    def _show_hud(self, text: str) -> None:
        self.render_view.set_hud_text(text)
        self._hud_clear_timer.start()

    def set_volume(self, value: float) -> None:
        clamped = max(0.0, min(1.0, float(value)))
        if self._muted and clamped > 0.0:
            self._muted = False
            self.mpv.mute = False
            self.vol_slider.setMuted(False)
            self.btn_mute.setIcon(theme_icon("audio-volume-high", QStyle.StandardPixmap.SP_MediaVolume))
        if abs(clamped - self._volume) < 1e-4:
            return
        self._volume = clamped
        self.mpv.volume = clamped * 100.0
        pct = int(round(self._volume * 100))
        self.vol_slider.setValue(pct)
        self._emit_mpris({"Volume": self._volume})

    def _reset_gesture_axis(self) -> None:
        self._gesture_axis = None
        if self._pending_seek_ms is not None:
            self._commit_gesture_seek()

    def _commit_gesture_seek(self) -> None:
        if self._pending_seek_ms is None:
            return
        target = self._pending_seek_ms
        self._pending_seek_ms = None
        self.seek_to(target)

    def wheelEvent(self, event: QWheelEvent) -> None:
        child = self.childAt(event.position().toPoint())
        if child is not None and (
            child is self.transcript_panel or self.transcript_panel.isAncestorOf(child)
        ):
            event.ignore()
            return

        phase = event.phase()
        if phase == Qt.ScrollPhase.ScrollEnd:
            self._reset_gesture_axis()
            event.accept()
            return

        px = event.pixelDelta()
        if not px.isNull():
            dx, dy = float(px.x()), float(px.y())
            px_mode = True
        else:
            ang = event.angleDelta()
            dx, dy = ang.x() / 8.0, ang.y() / 8.0
            px_mode = False

        if dx == 0.0 and dy == 0.0:
            event.ignore()
            return

        if self._gesture_axis is None:
            if abs(dx) >= abs(dy) and abs(dx) > 1.0:
                self._gesture_axis = "x"
            elif abs(dy) > 1.0:
                self._gesture_axis = "y"
            else:
                event.accept()
                return

        self._gesture_reset_timer.start()

        if self._gesture_axis == "x":
            if phase == Qt.ScrollPhase.ScrollMomentum:
                event.accept()
                return
            if self._duration_ms > 0:
                ms_per_unit = 35.0 if px_mode else 300.0
                delta_ms = int(dx * ms_per_unit * self.scrub_gesture_sign)
                base = self._pending_seek_ms if self._pending_seek_ms is not None else self.current_pos_ms()
                target = max(0, min(self._duration_ms, base + delta_ms))
                self._pending_seek_ms = target
                self.seek_slider.setValue(target)
                self._update_time_label(target, self._duration_ms)
                self._show_hud(f"Scrub: {fmt_time(target)}")
                if not self._seek_commit_timer.isActive():
                    self._seek_commit_timer.start()
        elif self._gesture_axis == "y":
            step = 0.004 if px_mode else 0.005
            self.set_volume(self._volume + dy * step * self.volume_gesture_sign)
            self._show_hud(f"Vol: {int(round(self._volume * 100))}%")

        event.accept()

    def _open_dialog(self) -> None:
        exts = " ".join(f"*{e}" for e in sorted(MEDIA_EXTS))
        audio_exts = " ".join(f"*{e}" for e in sorted(AUDIO_EXTS))
        video_exts = " ".join(f"*{e}" for e in sorted(VIDEO_EXTS))
        self.render_view.unsetCursor()
        try:
            path_str, _ = QFileDialog.getOpenFileName(
                self,
                "Open Media File",
                "",
                f"Media Files ({exts});;Video Files ({video_exts});;Audio Files ({audio_exts});;All Files (*)",
            )
        finally:
            if self.render_view.is_sbs_active():
                self.render_view.setCursor(Qt.CursorShape.BlankCursor)
        if path_str:
            self.load_media(Path(path_str))

    def _stop_worker(self) -> None:
        self._lock_poll_timer.stop()
        self._queued_transcribe_media = None
        if self._worker is None:
            self._release_transcribe_lock()
            return
        old = self._worker
        self._worker = None
        old.cancel()
        for sig in (old.cue_ready, old.backend_info, old.util_update, old.status_update, old.done, old.failed):
            try:
                sig.disconnect()
            except TypeError:
                pass
        if old.isRunning():
            self._retired_workers.append(old)
            old.finished.connect(
                lambda w=old: self._retired_workers.remove(w) if w in self._retired_workers else None
            )
        self._util_label = ""
        self.transcribe_bar.setVisible(False)
        self.seek_slider.set_buffer_value(0)
        self._release_transcribe_lock()

    def _ensure_model_downloaded(self, model_size: str) -> None:
        if find_ggml_model(model_size) is not None:
            self._show_hud(f"Model ready: {model_size}")
            return
        self._set_status_detail(f"Downloading ggml-{model_size}.bin...")
        self._show_hud(f"Downloading {model_size}...")
        self._set_transcribe_bar_style(queued=False)
        self.transcribe_bar.setRange(0, 0)
        self.transcribe_bar.setVisible(True)

        def _dl_thread() -> None:
            try:
                dest = download_ggml_model(model_size)
                QTimer.singleShot(
                    0,
                    lambda p=dest: (
                        self.transcribe_bar.setVisible(False),
                        self._set_status_detail(f"Downloaded {p.name}"),
                        self._show_hud(f"Ready: {p.name}"),
                    ),
                )
            except Exception as exc:
                QTimer.singleShot(
                    0,
                    lambda e=str(exc): (
                        self.transcribe_bar.setVisible(False),
                        self._set_status_detail(f"Model download failed: {e}"),
                        self._show_hud("Model download failed"),
                    ),
                )

        threading.Thread(target=_dl_thread, daemon=True).start()

    def _create_worker(self, media_path: Path) -> BaseWhisperWorker | None:
        cli_path = find_whisper_cli(self.whisper_cli_arg)
        if not cli_path:
            self._set_status_detail(
                "whisper-cli not found (pass --whisper-cli or build ~/whisper.cpp/build/bin/whisper-cli)"
            )
            return None
        model_path = find_ggml_model(self.model_size, self.whisper_model_arg)
        worker = WhisperCppWorker(
            media_path=media_path,
            cli_path=cli_path,
            model_path=model_path if model_path is not None else Path(f"ggml-{self.model_size}.bin"),
            device_pref=self.device_pref,
            language=self._whisper_lang,
            srt_mode=self._srt_export_mode,
            embed_mode=self._video_embed_mode,
            fallback_dir=self._subtitled_dir,
        )
        worker.model_size = self.model_size
        worker.download_missing_model = model_path is None and not self.whisper_model_arg
        if worker.download_missing_model:
            worker.model_path = None
        return worker

    def _update_transcribe_bar(self) -> None:
        if not self.transcribe_bar.isVisible():
            return
        if self._duration_ms > 0 and self._buffered_ms > 0:
            self.transcribe_bar.setRange(0, 1000)
            self.transcribe_bar.setValue(min(1000, int(self._buffered_ms * 1000 / self._duration_ms)))
            self.seek_slider.set_buffer_value(min(self._duration_ms, self._buffered_ms))
        else:
            self.transcribe_bar.setRange(0, 0)
            self.seek_slider.set_buffer_value(0)

    def _start_transcription(self, media_path: Path) -> None:
        self._stop_worker()
        self._edit_undo_stack.clear()
        self._edit_redo_stack.clear()
        self.cues = []
        self.cue_starts = []
        self.max_cue_dur = 0
        self._buffered_ms = 0
        self._backend_label = ""
        self._util_label = ""
        self._last_sub_text = ""
        self.render_view.set_subtitle("", placeholder=False)
        self._rebuild_transcript()
        self._emit_mpris({"CanGoNext": False, "CanGoPrevious": False})

        if not self._transcribe_lock.try_acquire():
            holder = self._transcribe_lock.active_pid()
            who = f" (PID {holder})" if holder and holder > 0 else ""
            self._queued_transcribe_media = media_path
            self._set_status_detail(f"Waiting for another instance to finish transcribing{who}...")
            self._set_transcribe_bar_style(queued=True)
            self.transcribe_bar.setRange(0, 0)
            self.transcribe_bar.setVisible(True)
            if holder != self._last_lock_holder:
                self._last_lock_holder = holder
                self._show_hud("Queued: Whisper busy in another window")
            self._lock_poll_timer.start()
            return
        self._last_lock_holder = None

        worker = self._create_worker(media_path)
        if worker is None:
            self._release_transcribe_lock()
            return

        worker.cue_ready.connect(self._on_live_cue)
        worker.backend_info.connect(self._on_backend_info)
        worker.util_update.connect(self._on_util_update)
        worker.status_update.connect(self._set_status_detail)
        worker.done.connect(self._on_transcription_done)
        worker.failed.connect(self._on_transcription_failed)
        self._worker = worker
        self._set_transcribe_bar_style(queued=False)
        self.transcribe_bar.setRange(0, 0)
        self.transcribe_bar.setVisible(True)
        worker.start()

    def _on_backend_info(self, label: str) -> None:
        self._backend_label = label
        self._refresh_status_bar()

    def _on_util_update(self, util_text: str) -> None:
        if util_text != self._util_label:
            self._util_label = util_text
            self._refresh_status_bar()

    def _manual_transcribe(self) -> None:
        if self.current_media:
            self._start_transcription(self.current_media)

    def _on_live_cue(self, cue: Cue) -> None:
        had_cues = bool(self.cues)
        if not self.cue_starts or cue.start_ms >= self.cue_starts[-1]:
            idx = len(self.cues)
            self.cues.append(cue)
            self.cue_starts.append(cue.start_ms)
        else:
            idx = bisect.bisect_right(self.cue_starts, cue.start_ms)
            self.cues.insert(idx, cue)
            self.cue_starts.insert(idx, cue.start_ms)
            if self._active_cue_idx >= idx:
                self._active_cue_idx += 1

        item = QListWidgetItem(self._format_cue_item(cue))
        self.transcript_list.insertItem(idx, item)
        needle = self.transcript_filter.text().strip().lower()
        if needle:
            item.setHidden(needle not in cue.text.lower())

        if not had_cues:
            self._emit_mpris({"CanGoNext": True, "CanGoPrevious": True})

        self.max_cue_dur = max(self.max_cue_dur, cue.end_ms - cue.start_ms)
        self._buffered_ms = max(self._buffered_ms, cue.end_ms)
        self._update_transcribe_bar()
        self._set_status_detail(f"{len(self.cues)} cues (buffered to {fmt_time(self._buffered_ms)})")
        self._sync_subtitle()

    def _on_transcription_done(self, count: int, srt_label: str) -> None:
        self._release_transcribe_lock()
        self._util_label = ""
        self.transcribe_bar.setVisible(False)
        self.seek_slider.set_buffer_value(self.seek_slider.maximum())
        if self.current_media is not None:
            self._srt_path = find_matching_srt(self.current_media, self._subtitled_dir) or self.current_media.with_suffix(".srt")
        self._set_status_detail(f"Saved {count} cues to {srt_label}")
        self._show_hud(f"Saved {srt_label}")

    def _on_transcription_failed(self, err: str) -> None:
        self._release_transcribe_lock()
        self._util_label = ""
        self.transcribe_bar.setVisible(False)
        self.seek_slider.set_buffer_value(0)
        self._set_status_detail(f"Transcribe error: {err}")

    def _record_recent_file(self, path: Path) -> None:
        if self._recent_files_limit <= 0:
            return
        p_str = str(path.resolve())
        self._recent_files = [p for p in self._recent_files if p != p_str]
        self._recent_files.insert(0, p_str)
        self._recent_files = self._recent_files[: self._recent_files_limit]
        self.settings.setValue("recent_files", self._recent_files)

    def _clear_recent_files(self) -> None:
        self._recent_files.clear()
        self.settings.setValue("recent_files", [])
        self._show_hud("Recent files cleared")

    def load_media(self, path: Path, force_transcribe: bool = False) -> None:
        if not path.is_file():
            self.status_label.setText(f"File not found: {path}")
            return

        if not self.render_view.is_gl_ready():
            self._pending_load = (path, force_transcribe)
            return

        self._save_playback_position()
        self._cancel_inline_edit()
        self._hibernate_timer.stop()
        self._hibernated = False
        self._waking_from_hibernate = False
        self._pos_cache_valid = False
        self._cached_pos_ms = 0
        self._chapters = []
        self.seek_slider.set_chapters([])
        self._video_rotate_deg = 0
        try:
            self.mpv.video_rotate = 0
        except Exception:
            pass
        if self._video_hflip:
            try:
                self.mpv.command("vf", "remove", "hflip")
            except Exception:
                pass
            self._video_hflip = False
        self.render_view.set_hibernated_frame(None)
        self.scrub_popup.hide()
        self._hover_state = None
        self._thumb_debounce_timer.stop()
        self._reembed_debounce_timer.stop()
        self._pending_thumb_req = None
        self._thumb_worker.cancel_current()
        self._thumb_cache.clear()
        self._edit_undo_stack.clear()
        self._edit_redo_stack.clear()
        self._stop_worker()
        self._clear_waveform()
        self._clear_ab_loop(announce=False)
        self._pending_seek_ms = None
        self._track_seq += 1
        self._duration_ms = 0
        self._eof = False
        self._paused = False
        self._hwdec_active = ""
        self._backend_label = ""
        self._util_label = ""
        self._embedded_sub_active = False
        self.current_media = path.resolve()
        self._record_recent_file(self.current_media)
        self._srt_path = None
        is_video_ext = self.current_media.suffix.lower() in VIDEO_EXTS
        self._video_ar = None
        self._video_zoom_pct = 100
        self._fit_pending = self._fit_window_to_video and is_video_ext
        self.render_view.set_has_video(is_video_ext)
        self._update_sbs_state()
        self.render_view.set_subtitle("", placeholder=False)
        self.render_view.set_show_subtitles(self._show_subtitles)
        self.setWindowTitle(f"{path.name} — SRT MPV Player")
        self.sub_offset_ms = 0
        self.offset_label.setText("0ms")
        self._last_sub_text = ""

        if not is_video_ext and self._show_waveform:
            self._start_waveform(self.current_media)

        srt_path = None if force_transcribe else find_matching_srt(self.current_media, self._subtitled_dir)
        if srt_path:
            self._srt_path = srt_path
            self.cues = parse_srt(srt_path)
            self.cue_starts = [c.start_ms for c in self.cues]
            self.max_cue_dur = max((c.end_ms - c.start_ms for c in self.cues), default=0)
            self._rebuild_transcript()
            self._set_status_detail(f"Loaded {len(self.cues)} cues from {srt_path.name}")
        elif force_transcribe or self._auto_transcribe:
            self._start_transcription(self.current_media)
        else:
            self.cues = []
            self.cue_starts = []
            self.max_cue_dur = 0
            self._rebuild_transcript()
            self._set_status_detail("No .srt found (auto-transcribe off — right-click to transcribe)")

        self._playback_rate = 1.0
        self.rate_combo.blockSignals(True)
        default_rate_idx = min(range(len(PLAYBACK_RATES)), key=lambda i: abs(PLAYBACK_RATES[i] - 1.0))
        self.rate_combo.setCurrentIndex(default_rate_idx)
        self.rate_combo.blockSignals(False)
        self.mpv.sid = "no"
        resume_ms = 0
        if self._resume_playback:
            saved_entry = self._load_playback_positions().get(str(self.current_media))
            if isinstance(saved_entry, dict):
                resume_ms = int(saved_entry.get("pos_ms", 0) or 0)
        try:
            self.mpv.start = f"{resume_ms / 1000.0:.3f}" if resume_ms > 0 else "none"
        except Exception:
            pass
        self.mpv.command("loadfile", str(self.current_media), "replace")
        try:
            self.mpv.start = "none"
        except Exception:
            pass
        if resume_ms > 0:
            self._cached_pos_ms = resume_ms
            self._pos_cache_valid = True
            QTimer.singleShot(200, lambda ms=resume_ms: self._show_hud(f"Resumed at {fmt_time(ms)}"))
        self.mpv.pause = False
        self.mpv.speed = 1.0
        if _is_removable_path(self.current_media):
            self._removable_watch_timer.start()
        else:
            self._removable_watch_timer.stop()
        self._refresh_playback_ui()
        self._emit_mpris({"Rate": 1.0})

        self._emit_mpris(
            {
                "Metadata": self.mpris_metadata(),
                "CanPlay": True,
                "CanPause": True,
                "CanGoNext": bool(self.cues),
                "CanGoPrevious": bool(self.cues),
            }
        )
        if self._mpris:
            self._mpris.emit_seeked(0)

    def set_paused(self, paused: bool) -> None:
        if self.current_media is None:
            return
        if self._hibernated:
            if not paused:
                self._wake_from_hibernate(play=True, seek_ms=0 if self._eof else None)
            return
        if not paused and self._eof:
            self.seek_to(0)
        self.mpv.pause = paused
        self._paused = paused
        self._refresh_playback_ui()

    def stop_playback(self) -> None:
        self._save_playback_position()
        self._cancel_inline_edit()
        self._hibernate_timer.stop()
        self._hibernated = False
        self._waking_from_hibernate = False
        self._pos_cache_valid = False
        self._cached_pos_ms = 0
        self._chapters = []
        self.seek_slider.set_chapters([])
        self._video_rotate_deg = 0
        self._video_hflip = False
        self.render_view.set_hibernated_frame(None)
        self.scrub_popup.hide()
        self._thumb_worker.cancel_current()
        self._thumb_cache.clear()
        self._clear_ab_loop(announce=False)
        self._clear_waveform()
        self.mpv.command("stop")
        self.current_media = None
        self._srt_path = None
        self._duration_ms = 0
        self.seek_slider.setValue(0)
        self._update_time_label(0, 0)
        self.render_view.set_has_video(False)
        self._refresh_playback_ui()
        _release_os_memory()

    def toggle_play(self) -> None:
        if self.current_media is None:
            return
        if self._hibernated:
            self._wake_from_hibernate(play=True, seek_ms=0 if self._eof else None)
            return
        if self._eof:
            self.seek_to(0)
            self.mpv.pause = False
            self._paused = False
        else:
            currently_paused = bool(self.mpv.pause)
            self.mpv.pause = not currently_paused
            self._paused = not currently_paused
        self._refresh_playback_ui()

    def seek_to(self, pos_ms: int) -> None:
        if self.current_media is None:
            return
        target = max(0, min(self._duration_ms, pos_ms)) if self._duration_ms > 0 else max(0, pos_ms)
        if self._hibernated:
            self._wake_from_hibernate(play=False, seek_ms=target)
            if self._mpris:
                self._mpris.emit_seeked(target)
            return
        try:
            self.mpv.command("seek", target / 1000.0, "absolute", "exact")
        except Exception:
            return
        if self._mpris:
            self._mpris.emit_seeked(target)
        self._sync_subtitle()

    def seek_relative(self, delta_ms: int) -> None:
        self.seek_to(self.current_pos_ms() + delta_ms)

    def jump_cue(self, direction: int) -> None:
        if not self.cues:
            return
        pos = self.current_pos_ms() + self.sub_offset_ms
        idx = bisect.bisect_right(self.cue_starts, pos) - 1
        if direction < 0:
            if idx >= 0 and pos - self.cues[idx].start_ms > 500:
                target_idx = idx
            else:
                target_idx = max(0, idx - 1)
        else:
            target_idx = min(len(self.cues) - 1, idx + 1)

        target_ms = max(0, self.cues[target_idx].start_ms - self.sub_offset_ms)
        self.seek_to(target_ms)

    def adjust_offset(self, delta_ms: int) -> None:
        self.sub_offset_ms += delta_ms
        self.offset_label.setText(f"{self.sub_offset_ms:+d}ms")
        self._show_hud(f"Offset: {self.sub_offset_ms:+d}ms")
        self._sync_subtitle()

    def _on_duration(self, duration_ms: int) -> None:
        if self._closing:
            return
        self._duration_ms = duration_ms
        self.seek_slider.setRange(0, duration_ms)
        self._update_time_label(self.current_pos_ms(), duration_ms)
        self._update_transcribe_bar()
        self._emit_mpris({"Metadata": self.mpris_metadata(), "CanSeek": duration_ms > 0})

    def _on_seek_drag(self, pos_ms: int) -> None:
        self._update_time_label(pos_ms, self._duration_ms)
        self._drag_seek_ms = pos_ms
        if not self._drag_seek_timer.isActive():
            self._drag_seek_timer.start()

    def _commit_drag_seek(self) -> None:
        target = self._drag_seek_ms
        self._drag_seek_ms = None
        if target is None or self.current_media is None:
            return
        clamped = max(0, min(self._duration_ms, target)) if self._duration_ms > 0 else max(0, target)
        if self._hibernated:
            self._wake_from_hibernate(play=False, seek_ms=clamped)
            return
        try:
            self.mpv.command("seek", clamped / 1000.0, "absolute", "keyframes")
        except Exception:
            pass

    def _on_seek_release(self) -> None:
        self._drag_seek_timer.stop()
        self._drag_seek_ms = None
        self._dragging_slider = False
        self.seek_to(self.seek_slider.value())

    def _sync_subtitle(self) -> None:
        if self._closing or self.current_media is None:
            return
        pos = self._pending_seek_ms if self._pending_seek_ms is not None else self.current_pos_ms()
        if not self._dragging_slider and self._pending_seek_ms is None:
            min_step = max(50, self._duration_ms // max(1, self.seek_slider.width() * 2))
            if (
                pos == 0
                or pos >= self._duration_ms
                or abs(pos - self.seek_slider.value()) >= min_step
            ):
                self.seek_slider.setValue(pos)
            self._update_time_label(pos, self._duration_ms)

        if self._duration_ms > 0:
            self.render_view.set_progress_ratio(pos / self._duration_ms)
        if self.render_view.is_sbs_active():
            self.render_view.update_sbs_hud_state(
                pos_ms=pos,
                duration_ms=self._duration_ms,
                paused=self._paused,
                rate=self._playback_rate,
                show_subs=self._show_subtitles,
                font_px=self._sub_font_px,
                sbs_mode=self._sbs_mode,
                sbs_depth_px=self._sbs_depth_px,
                is_fullscreen=self.isFullScreen(),
            )

        if not self.cues:
            return

        t = pos + self.sub_offset_ms
        idx = bisect.bisect_right(self.cue_starts, t) - 1
        active_texts: list[str] = []
        active_idx = -1
        while idx >= 0 and (t - self.cues[idx].start_ms) <= self.max_cue_dur:
            if self.cues[idx].start_ms <= t <= self.cues[idx].end_ms:
                if active_idx == -1:
                    active_idx = idx
                active_texts.append(self.cues[idx].text)
            idx -= 1

        text = "\n".join(reversed(active_texts))
        if text != self._last_sub_text:
            self._last_sub_text = text
            self.render_view.set_subtitle(text, placeholder=False)

        if active_idx != self._active_cue_idx and not self.inline_editor.isVisible():
            self._active_cue_idx = active_idx
            if 0 <= active_idx < self.transcript_list.count():
                sb = self.transcript_list.verticalScrollBar()
                prev_scroll = sb.value()
                self._programmatic_scroll = True
                try:
                    self.transcript_list.setCurrentRow(active_idx)
                    item = self.transcript_list.item(active_idx)
                    if (
                        self._transcript_auto_scroll
                        and item
                        and not item.isHidden()
                        and not self.transcript_list.underMouse()
                    ):
                        self.transcript_list.scrollToItem(item, QAbstractItemView.ScrollHint.PositionAtCenter)
                    else:
                        sb.setValue(prev_scroll)
                finally:
                    self._programmatic_scroll = False

    def load_srt(self, srt_path: Path) -> None:
        if not srt_path.is_file():
            self._set_status_detail(f"SRT not found: {srt_path}")
            return

        self._cancel_inline_edit()
        self._stop_worker()
        self._edit_undo_stack.clear()
        self._edit_redo_stack.clear()
        self._srt_path = srt_path.resolve()
        self.cues = parse_srt(self._srt_path)
        self.cue_starts = [c.start_ms for c in self.cues]
        self.max_cue_dur = max((c.end_ms - c.start_ms for c in self.cues), default=0)
        self.sub_offset_ms = 0
        self.offset_label.setText("0ms")
        self._last_sub_text = ""
        self._transcript_auto_scroll = True

        self._embedded_sub_active = False
        try:
            self.mpv.sid = "no"
        except Exception:
            pass
        self.render_view.set_show_subtitles(self._show_subtitles)

        self._rebuild_transcript()
        self._sync_subtitle()
        self._set_status_detail(f"Loaded {len(self.cues)} cues from {self._srt_path.name}")
        self._show_hud(f"Loaded: {self._srt_path.name}")
        self._emit_mpris({"CanGoNext": bool(self.cues), "CanGoPrevious": bool(self.cues)})

    def _classify_dropped_files(self, mime) -> tuple[Path | None, Path | None]:
        if not mime.hasUrls():
            return None, None
        media: Path | None = None
        srt: Path | None = None
        for url in mime.urls():
            if not url.isLocalFile():
                continue
            path = Path(url.toLocalFile())
            if not path.is_file():
                continue
            ext = path.suffix.lower()
            if media is None and ext in MEDIA_EXTS:
                media = path
            elif srt is None and ext == ".srt":
                srt = path
        return media, srt

    def _can_accept_drop(self, mime) -> bool:
        media, srt = self._classify_dropped_files(mime)
        return media is not None or (srt is not None and self.current_media is not None)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if self._can_accept_drop(event.mimeData()):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event: QDragMoveEvent) -> None:
        if self._can_accept_drop(event.mimeData()):
            event.acceptProposedAction()
        else:
            event.ignore()

    def _extract_dropped_videos(self, mime) -> list[Path]:
        if not mime.hasUrls():
            return []
        videos: list[Path] = []
        for url in mime.urls():
            if not url.isLocalFile():
                continue
            path = Path(url.toLocalFile())
            if path.is_file() and path.suffix.lower() in VIDEO_EXTS:
                videos.append(path)
        return videos

    def _launch_live3d_subprocess(self) -> bool:
        if self.current_media is None or not self.current_media.is_file():
            self._show_hud("No video file loaded")
            return False
        target = str(self.current_media.resolve())
        base = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
        frozen_sibling = base.parent / "srt-mpv-live3d" / "srt-mpv-live3d.exe"
        live3d_bin = (
            str(frozen_sibling)
            if frozen_sibling.is_file()
            else (shutil.which("srt-mpv-live3d") or shutil.which("srt-mpv-live3d.exe"))
        )
        sibling = base / "srt_mpv_live3d.py"
        if live3d_bin:
            cmd = [live3d_bin, "--hwdec", self.hwdec_pref, target]
        elif sibling.is_file():
            cmd = [sys.executable, str(sibling), "--hwdec", self.hwdec_pref, target]
        else:
            self._show_hud("srt-mpv-live3d not found")
            return False
        try:
            if sys.platform == "win32":
                flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
                subprocess.Popen(cmd, creationflags=flags)
            else:
                subprocess.Popen(cmd, start_new_session=True)
            self._show_hud("Opened in Live 3D")
            return True
        except OSError as exc:
            self._show_hud(f"Live 3D launch failed: {exc}")
            return False

    def _launch_compare_subprocess(self, videos: list[Path]) -> bool:
        pair = [str(p.resolve()) for p in videos[:2]]
        base = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
        frozen_sibling = base.parent / "srt-mpv-compare" / "srt-mpv-compare.exe"
        compare_bin = (
            str(frozen_sibling)
            if frozen_sibling.is_file()
            else (shutil.which("srt-mpv-compare") or shutil.which("srt-mpv-compare.exe"))
        )
        sibling = base / "srt_mpv_compare.py"
        if compare_bin:
            cmd = [compare_bin, "--hwdec", self.hwdec_pref, *pair]
        elif sibling.is_file():
            cmd = [sys.executable, str(sibling), "--hwdec", self.hwdec_pref, *pair]
        else:
            self._show_hud("srt-mpv-compare not found")
            return False
        try:
            if sys.platform == "win32":
                flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
                subprocess.Popen(cmd, creationflags=flags)
            else:
                subprocess.Popen(cmd, start_new_session=True)
            extra = f" (first 2 of {len(videos)})" if len(videos) > 2 else ""
            self._show_hud(f"Opened Compare window{extra}")
            return True
        except OSError as exc:
            self._show_hud(f"Compare launch failed: {exc}")
            return False

    def dropEvent(self, event: QDropEvent) -> None:
        videos = self._extract_dropped_videos(event.mimeData())
        if len(videos) >= 2:
            event.acceptProposedAction()
            self._launch_compare_subprocess(videos)
            return
        media, srt = self._classify_dropped_files(event.mimeData())
        if media is not None:
            event.acceptProposedAction()
            self.load_media(media)
            if srt is not None:
                self.load_srt(srt)
        elif srt is not None and self.current_media is not None:
            event.acceptProposedAction()
            self.load_srt(srt)
        else:
            event.ignore()

    def closeEvent(self, event: QCloseEvent) -> None:
        self._save_playback_position()
        self._closing = True
        for timer in (
            self.sync_timer,
            self._filter_timer,
            self._gesture_reset_timer,
            self._seek_commit_timer,
            self._hud_clear_timer,
            self._fs_hide_timer,
            self._minimal_hide_timer,
            self._lock_poll_timer,
            self._thumb_debounce_timer,
            self._hibernate_timer,
            self._removable_watch_timer,
            self._reembed_debounce_timer,
            self._drag_seek_timer,
            self._aspect_resize_timer,
            self._stats_timer,
            self.render_view._sbs_cursor_timer,
            self.render_view._sbs_hud_hide_timer,
            self.render_view._click_timer,
        ):
            timer.stop()
        self._cancel_inline_edit()
        self.scrub_popup.hide()
        self.settings.setValue("volume", self._volume)
        self.settings.setValue("rate", 1.0)
        self.settings.setValue("sub_font_px", self._sub_font_px)
        self.settings.setValue("show_subtitles", self._show_subtitles)
        self.settings.setValue("show_transcript", self._pre_fs_sidebar)
        self.settings.setValue("keep_on_top_playing", self._keep_on_top_playing)
        self.settings.setValue("burn_subs_screenshot", self._burn_subs_screenshot)
        self.settings.setValue("copy_screenshot_clipboard", self._copy_screenshot_clipboard)
        self.settings.setValue("show_waveform", self._show_waveform)
        self.settings.setValue("show_status_bar", self._show_status_bar)
        self._persist_settings()
        if not self.isFullScreen():
            self.settings.setValue("geometry", self.saveGeometry())
            self.settings.setValue("splitter_sizes", self.splitter.sizes())

        self._set_keep_above(False)
        if getattr(self, "_sleep_signal_connected", False) and HAS_QT_DBUS:
            try:
                QDBusConnection.systemBus().disconnect(
                    "org.freedesktop.login1",
                    "/org/freedesktop/login1",
                    "org.freedesktop.login1.Manager",
                    "PrepareForSleep",
                    self._on_prepare_for_sleep,
                )
            except Exception:
                pass
            self._sleep_signal_connected = False
        if self._mpris:
            self._mpris.close()
        self._stop_worker()
        self._stop_waveform_worker()
        self._thumb_cache.clear()
        if self._thumb_worker.isRunning():
            self._thumb_worker.shutdown()
            self._thumb_worker.wait(500)
        for w in list(self._retired_workers):
            if not w.wait(400):
                w.force_kill()
                w.wait(500)
        for w in list(self._retired_wave_workers):
            if not w.wait(250):
                w.force_kill()
                w.wait(250)

        self.render_view.set_hibernated_frame(None)
        self.render_view.shutdown_gl()
        self.mpv.terminate()
        _release_os_memory()
        event.accept()


def forward_to_existing_instance(file_path: Path | None) -> bool:
    if not HAS_QT_DBUS:
        return False
    bus = QDBusConnection.sessionBus()
    if not bus.isConnected():
        return False
    iface = bus.interface()
    if iface is None or not iface.isServiceRegistered(MPRIS_SERVICE):
        return False

    if file_path is not None:
        raw = str(file_path)
        uri = raw if raw.startswith("file://") else QUrl.fromLocalFile(str(file_path.resolve())).toString()
        msg = QDBusMessage.createMethodCall(
            MPRIS_SERVICE, MPRIS_PATH, "org.mpris.MediaPlayer2.Player", "OpenUri"
        )
        msg.setArguments([uri])
        reply = bus.call(msg)
        if reply.type() == QDBusMessage.MessageType.ErrorMessage:
            return False

    raise_msg = QDBusMessage.createMethodCall(
        MPRIS_SERVICE, MPRIS_PATH, "org.mpris.MediaPlayer2", "Raise"
    )
    reply = bus.call(raise_msg)
    return reply.type() != QDBusMessage.MessageType.ErrorMessage


def _ipc_server_name() -> str:
    if sys.platform != "win32":
        xdg_rt = os.environ.get("XDG_RUNTIME_DIR")
        if xdg_rt and os.path.isdir(xdg_rt):
            return str(Path(xdg_rt) / "srt-mpv-player.sock")
        if hasattr(os, "getuid"):
            return f"srt-mpv-player-{os.getuid()}"
    user = re.sub(r"[^A-Za-z0-9_.-]+", "_", os.environ.get("USERNAME", "user"))
    return f"srt-mpv-player-{user}"


def _send_to_primary_host(payload: dict) -> bool:
    if not HAS_QT_NETWORK:
        return False
    sock = QLocalSocket()
    sock.connectToServer(_ipc_server_name())
    if not sock.waitForConnected(250):
        return False
    try:
        data = (json.dumps(payload) + "\n").encode("utf-8")
        sock.write(data)
        sock.flush()
        sock.waitForBytesWritten(500)
        if sock.waitForReadyRead(1500):
            resp = bytes(sock.readAll()).decode("utf-8", errors="ignore").strip()
            return resp == "OK"
    finally:
        sock.disconnectFromServer()
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Wayland libmpv SRT media player with live Whisper")
    parser.add_argument("file", nargs="?", type=Path, help="Audio or video file to open")
    parser.add_argument(
        "--backend",
        default=None,
        choices=["auto", "whisper-cpp"],
        help="Override transcription backend for this session",
    )
    parser.add_argument("--model", default=None, help="Override model name or .bin path for this session")
    parser.add_argument(
        "--device",
        default=None,
        choices=["auto", "vulkan", "cuda", "rocm", "sycl", "cpu"],
        help="Override Whisper inference device for this session",
    )
    parser.add_argument(
        "--hwdec",
        default=None,
        help="Override libmpv hwdec mode for this session (e.g. auto-copy, vaapi, vulkan-copy, no)",
    )
    parser.add_argument(
        "--audio-shot-size",
        default=None,
        help="Override audio-only subtitle screenshot resolution (e.g. 1920x1080)",
    )
    parser.add_argument("--whisper-cli", type=Path, default=None, help="Path to whisper.cpp whisper-cli binary")
    parser.add_argument("--whisper-model", type=Path, default=None, help="Path to GGML .bin model file")
    parser.add_argument("--force-transcribe", action="store_true", help="Ignore existing .srt and re-transcribe")
    parser.add_argument("--invert-gestures", action="store_true", default=None, help="Invert two-finger scrub/volume direction")
    parser.add_argument("--new-instance", action="store_true", help="Open a new window (shares host process unless --separate-process)")
    parser.add_argument("--reuse-instance", action="store_true", help="Forward file to an existing window instead of opening a new one")
    parser.add_argument("--separate-process", action="store_true", help="Force an isolated OS process instead of sharing the multi-window host")
    args = parser.parse_args()

    gl_fmt = QSurfaceFormat()
    gl_fmt.setVersion(3, 3)
    gl_fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    if QSettings("srt-mpv-player", "srt-mpv-player").value("hdr_mode", "auto") == "passthrough":
        gl_fmt.setRedBufferSize(10)
        gl_fmt.setGreenBufferSize(10)
        gl_fmt.setBlueBufferSize(10)
        gl_fmt.setAlphaBufferSize(2)
    QSurfaceFormat.setDefaultFormat(gl_fmt)

    app = QApplication(sys.argv)
    app.setDesktopFileName("srt-mpv-player")
    app.setWindowIcon(load_app_icon())
    try:
        locale.setlocale(locale.LC_NUMERIC, "C")
    except locale.Error:
        pass

    reuse_pref = QSettings("srt-mpv-player", "srt-mpv-player").value(
        "reuse_existing_instance", False, type=bool
    )
    should_reuse = (args.reuse_instance or reuse_pref) and not args.new_instance

    if not args.separate_process:
        ipc_payload = {
            "file": str(args.file.resolve()) if args.file is not None else None,
            "reuse": should_reuse,
            "backend": args.backend,
            "model": args.model,
            "device": args.device,
            "hwdec": args.hwdec,
            "audio_shot_size": args.audio_shot_size,
            "whisper_cli": str(args.whisper_cli) if args.whisper_cli else None,
            "whisper_model": str(args.whisper_model) if args.whisper_model else None,
            "force_transcribe": bool(args.force_transcribe),
            "invert_gestures": args.invert_gestures,
        }
        if _send_to_primary_host(ipc_payload):
            sys.exit(0)

    if should_reuse and forward_to_existing_instance(args.file):
        sys.exit(0)

    windows: list[SrtMpvPlayer] = []

    def _spawn_window(
        file_path: Path | None,
        *,
        backend: str | None = None,
        model_size: str | None = None,
        device_pref: str | None = None,
        hwdec: str | None = None,
        audio_shot_size: str | None = None,
        whisper_cli: Path | None = None,
        whisper_model: Path | None = None,
        force_transcribe: bool = False,
        invert_gestures: bool | None = None,
    ) -> SrtMpvPlayer:
        w = SrtMpvPlayer(
            initial_file=file_path,
            backend=backend,
            model_size=model_size,
            device_pref=device_pref,
            hwdec=hwdec,
            audio_shot_size=audio_shot_size,
            whisper_cli=whisper_cli,
            whisper_model=whisper_model,
            force_transcribe=force_transcribe,
            invert_gestures=invert_gestures,
        )
        w.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        windows.append(w)

        def _on_destroyed(_obj=None, target=w) -> None:
            if target in windows:
                windows.remove(target)
            _release_os_memory()

        w.destroyed.connect(_on_destroyed)
        w.show()
        return w

    server: QLocalServer | None = None
    if HAS_QT_NETWORK and not args.separate_process:
        srv_name = _ipc_server_name()
        QLocalServer.removeServer(srv_name)
        server = QLocalServer(app)
        if server.listen(srv_name):
            def _handle_ipc_connection() -> None:
                assert server is not None
                while server.hasPendingConnections():
                    conn = server.nextPendingConnection()
                    if conn is None:
                        continue
                    if conn.waitForReadyRead(1000):
                        raw = bytes(conn.readAll()).decode("utf-8", errors="ignore").strip()
                        try:
                            req = json.loads(raw)
                        except Exception:
                            req = {}
                        f_str = req.get("file")
                        f_path = Path(f_str) if f_str else None
                        want_reuse = bool(req.get("reuse", False))
                        if want_reuse and windows:
                            target = next((w for w in reversed(windows) if not w._closing), None)
                            if target is not None:
                                if f_path is not None:
                                    target.load_media(f_path, force_transcribe=bool(req.get("force_transcribe", False)))
                                target.showNormal()
                                target.raise_()
                                target.activateWindow()
                            else:
                                _spawn_window(
                                    f_path,
                                    backend=req.get("backend"),
                                    model_size=req.get("model"),
                                    device_pref=req.get("device"),
                                    hwdec=req.get("hwdec"),
                                    audio_shot_size=req.get("audio_shot_size"),
                                    whisper_cli=Path(req["whisper_cli"]) if req.get("whisper_cli") else None,
                                    whisper_model=Path(req["whisper_model"]) if req.get("whisper_model") else None,
                                    force_transcribe=bool(req.get("force_transcribe", False)),
                                    invert_gestures=req.get("invert_gestures"),
                                )
                        else:
                            _spawn_window(
                                f_path,
                                backend=req.get("backend"),
                                model_size=req.get("model"),
                                device_pref=req.get("device"),
                                hwdec=req.get("hwdec"),
                                audio_shot_size=req.get("audio_shot_size"),
                                whisper_cli=Path(req["whisper_cli"]) if req.get("whisper_cli") else None,
                                whisper_model=Path(req["whisper_model"]) if req.get("whisper_model") else None,
                                force_transcribe=bool(req.get("force_transcribe", False)),
                                invert_gestures=req.get("invert_gestures"),
                            )
                        conn.write(b"OK\n")
                        conn.flush()
                        conn.waitForBytesWritten(500)
                    conn.disconnectFromServer()
                    conn.deleteLater()

            server.newConnection.connect(_handle_ipc_connection)
        else:
            server = None

    _spawn_window(
        args.file,
        backend=args.backend,
        model_size=args.model,
        device_pref=args.device,
        hwdec=args.hwdec,
        audio_shot_size=args.audio_shot_size,
        whisper_cli=args.whisper_cli,
        whisper_model=args.whisper_model,
        force_transcribe=args.force_transcribe,
        invert_gestures=args.invert_gestures,
    )
    rc = app.exec()
    if server is not None:
        server.close()
    sys.exit(rc)


if __name__ == "__main__":
    main()
