"""3D Side-by-Side detection and single-eye-space canvas HUD."""
import re
from pathlib import Path

from PyQt6.QtCore import QPointF, QRect, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF, QRegion

from .subtitles import fmt_time

SBS_MODES: list[tuple[str, str]] = [
    ("auto", "Auto (filename / video metadata)"),
    ("force", "Force Dual-Eye SBS"),
    ("off", "Off"),
]

SBS_NAME_RE = re.compile(
    r"(?:^|[\s._-])(?:3d[-._]?)?(?:h[-._]?|half[-._]?|full[-._]?)?sbs(?:[-._]?3d)?(?:$|[\s._-])",
    re.IGNORECASE,
)

def detect_sbs_video(media_path: Path | None, video_params: dict | None = None) -> bool:
    if isinstance(video_params, dict):
        stereo = str(video_params.get("stereo-in", "") or "").lower()
        if "sbs" in stereo or "sidebyside" in stereo:
            return True
        w = video_params.get("dw") or video_params.get("w")
        h = video_params.get("dh") or video_params.get("h")
        if isinstance(w, (int, float)) and isinstance(h, (int, float)) and h > 0 and (w / h) >= 3.0:
            return True
    if media_path is not None and SBS_NAME_RE.search(media_path.stem):
        return True
    return False


class SbsCanvasHud:
    """Single-eye coordinate-space (0..half_w, 0..h) dual-eye canvas HUD for Full-SBS 3D displays."""

    SPEED_PRESETS = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
    DEPTH_PRESETS = (("0px", 0), ("8px", 8), ("16px", 16), ("24px", 24), ("-12px", -12))

    def __init__(self) -> None:
        self.visible: bool = False
        self.menu_open: bool = False
        self.cursor_in_view: bool = False
        self.eye_x: float = 0.0
        self.eye_y: float = 0.0
        self.hover_id: str = ""
        self.scrub_dragging: bool = False
        self.scrub_hover_ratio: float | None = None
        self.scrub_hover_label: str = ""

        # Lightweight state snapshot pushed by SrtMpvPlayer
        self.pos_ms: int = 0
        self.duration_ms: int = 0
        self.paused: bool = True
        self.rate: float = 1.0
        self.show_subs: bool = True
        self.font_px: int = 23
        self.sbs_mode: str = "auto"
        self.sbs_depth_px: int = 12
        self.is_fullscreen: bool = False

        # Cached eye-local hit geometry
        self._bar_rect: QRectF = QRectF()
        self._scrub_rect: QRectF = QRectF()
        self._menu_rect: QRectF = QRectF()
        self._hit_items: list[tuple[str, object, QRectF]] = []

    @staticmethod
    def map_pointer(x: float, y: float, full_w: int, h: int) -> tuple[float, float]:
        half_w = max(1.0, full_w * 0.5)
        eye_x = float(x) % half_w
        eye_y = max(0.0, min(max(1.0, float(h) - 1.0), float(y)))
        return (eye_x, eye_y)

    @staticmethod
    def scale_for(half_w: float, h: float) -> float:
        return max(0.45, min(1.25, min(half_w / 1920.0, h / 1080.0)))

    def bar_lift_px(self, half_w: float, h: float) -> float:
        if not self.visible:
            return 0.0
        sc = self.scale_for(half_w, h)
        return (126.0 * sc) + 18.0

    @staticmethod
    def cursor_dirty_region(
        old_pos: tuple[float, float] | None,
        new_pos: tuple[float, float] | None,
        full_w: int,
        h: int,
    ) -> QRegion:
        half_w = full_w // 2
        pad = 36
        reg = QRegion()
        for pt in (old_pos, new_pos):
            if pt is None:
                continue
            ex, ey = int(round(pt[0])), int(round(pt[1]))
            reg = reg.united(QRect(ex - 8, ey - 8, pad + 16, pad + 16))
            reg = reg.united(QRect(half_w + ex - 8, ey - 8, pad + 16, pad + 16))
        return reg.intersected(QRect(0, 0, full_w, h))

    def layout_eye(self, half_w: float, h: float) -> None:
        sc = self.scale_for(half_w, h)
        self._hit_items = []

        # Bottom control strip (spans ~88% of eye width)
        bar_w = min(half_w - 32.0 * sc, max(320.0, half_w * 0.88))
        bar_h = 112.0 * sc
        bar_x = (half_w - bar_w) * 0.5
        bar_y = h - bar_h - 18.0 * sc
        self._bar_rect = QRectF(bar_x, bar_y, bar_w, bar_h)

        # Scrub track (top row of strip)
        pad_x = 22.0 * sc
        scrub_y = bar_y + 12.0 * sc
        scrub_h = 28.0 * sc
        self._scrub_rect = QRectF(bar_x + pad_x, scrub_y, max(60.0, bar_w - 2.0 * pad_x), scrub_h)

        # Control buttons (bottom row of strip)
        btn_y = bar_y + 48.0 * sc
        btn_h = 50.0 * sc
        gap = 10.0 * sc
        x = bar_x + pad_x

        def add_strip_btn(action: str, payload: object, width: float) -> None:
            nonlocal x
            r = QRectF(x, btn_y, width, btn_h)
            self._hit_items.append((action, payload, r))
            x += width + gap

        add_strip_btn("play_pause", None, 118.0 * sc)
        add_strip_btn("speed_cycle", None, 110.0 * sc)
        add_strip_btn("toggle_subs", None, 146.0 * sc)
        # Right-aligned buttons: Menu + Fullscreen
        fs_w = 136.0 * sc
        menu_w = 122.0 * sc
        fs_x = bar_x + bar_w - pad_x - fs_w
        menu_x = fs_x - gap - menu_w
        self._hit_items.append(("toggle_menu", None, QRectF(menu_x, btn_y, menu_w, btn_h)))
        self._hit_items.append(("toggle_fullscreen", None, QRectF(fs_x, btn_y, fs_w, btn_h)))

        # Centered dual-eye menu
        if self.menu_open:
            mw = min(half_w - 48.0 * sc, 780.0 * sc)
            mh = min(h - bar_h - 60.0 * sc, 450.0 * sc)
            mx = (half_w - mw) * 0.5
            my = max(24.0 * sc, (h - bar_h - mh) * 0.5)
            self._menu_rect = QRectF(mx, my, mw, mh)

            mpad = 24.0 * sc
            row_h = 52.0 * sc
            row_gap = 14.0 * sc
            label_w = 165.0 * sc
            content_x = mx + mpad + label_w
            content_w = max(120.0, mw - 2.0 * mpad - label_w)
            ry = my + 62.0 * sc

            # Row 1: Playback Speed presets
            n_spd = len(self.SPEED_PRESETS)
            sw = (content_w - (n_spd - 1) * 8.0 * sc) / n_spd
            for i, spd in enumerate(self.SPEED_PRESETS):
                r = QRectF(content_x + i * (sw + 8.0 * sc), ry, sw, row_h)
                self._hit_items.append(("set_speed", spd, r))
            ry += row_h + row_gap

            # Row 2: Subtitles toggle + Font - / +
            sub_btns = [("toggle_subs", None), ("font_step", -2), ("font_step", 2)]
            bw3 = (content_w - 2 * 10.0 * sc) / 3.0
            for i, (act, val) in enumerate(sub_btns):
                r = QRectF(content_x + i * (bw3 + 10.0 * sc), ry, bw3, row_h)
                self._hit_items.append((act, val, r))
            ry += row_h + row_gap

            # Row 3: 3D SBS Mode (Auto / Force / Off)
            mode_btns = [("set_sbs_mode", "auto"), ("set_sbs_mode", "force"), ("set_sbs_mode", "off")]
            for i, (act, val) in enumerate(mode_btns):
                r = QRectF(content_x + i * (bw3 + 10.0 * sc), ry, bw3, row_h)
                self._hit_items.append((act, val, r))
            ry += row_h + row_gap

            # Row 4: 3D SBS Depth presets
            n_dep = len(self.DEPTH_PRESETS)
            dw = (content_w - (n_dep - 1) * 8.0 * sc) / n_dep
            for i, (_lbl, px) in enumerate(self.DEPTH_PRESETS):
                r = QRectF(content_x + i * (dw + 8.0 * sc), ry, dw, row_h)
                self._hit_items.append(("set_sbs_depth", px, r))
            ry += row_h + row_gap

            # Row 5: Fullscreen / Close Menu
            bw2 = (content_w - 10.0 * sc) / 2.0
            self._hit_items.append(("toggle_fullscreen", None, QRectF(content_x, ry, bw2, row_h)))
            self._hit_items.append(("close_menu", None, QRectF(content_x + bw2 + 10.0 * sc, ry, bw2, row_h)))
        else:
            self._menu_rect = QRectF()

    def hit_test(self, eye_x: float, eye_y: float, half_w: float, h: float) -> tuple[str, object] | None:
        if not self.visible and not self.menu_open:
            return None
        self.layout_eye(half_w, h)
        pt = QPointF(eye_x, eye_y)
        # Menu items take priority when menu is open
        if self.menu_open:
            for action, payload, rect in reversed(self._hit_items):
                if self._menu_rect.contains(rect.center()) and rect.contains(pt):
                    return (action, payload)
            if self._menu_rect.contains(pt):
                return ("menu_bg", None)
        if self.visible:
            if self._scrub_rect.contains(pt):
                ratio = max(0.0, min(1.0, (eye_x - self._scrub_rect.left()) / max(1.0, self._scrub_rect.width())))
                return ("scrub", ratio)
            for action, payload, rect in self._hit_items:
                if self._bar_rect.contains(rect.center()) and rect.contains(pt):
                    return (action, payload)
            if self._bar_rect.contains(pt):
                return ("bar_bg", None)
        return None

    def is_hovering_ui(self, half_w: float, h: float) -> bool:
        return self.hit_test(self.eye_x, self.eye_y, half_w, h) is not None

    def scrub_ratio_for_x(self, eye_x: float, half_w: float, h: float) -> float:
        self.layout_eye(half_w, h)
        return max(0.0, min(1.0, (eye_x - self._scrub_rect.left()) / max(1.0, self._scrub_rect.width())))

    def _btn_label_and_active(self, action: str, payload: object) -> tuple[str, bool]:
        if action == "play_pause":
            return ("Play" if self.paused else "Pause", not self.paused)
        if action == "speed_cycle":
            return (f"{self.rate:g}x", abs(self.rate - 1.0) > 1e-3)
        if action == "toggle_subs":
            return ("Subs: ON" if self.show_subs else "Subs: OFF", self.show_subs)
        if action == "toggle_menu":
            return ("Menu", self.menu_open)
        if action == "toggle_fullscreen":
            return ("Exit FS" if self.is_fullscreen else "Fullscreen", self.is_fullscreen)
        if action == "set_speed":
            return (f"{float(payload):g}x", abs(self.rate - float(payload)) < 1e-3)
        if action == "font_step":
            return (f"Font - ({self.font_px})" if int(payload) < 0 else f"Font + ({self.font_px})", False)
        if action == "set_sbs_mode":
            labels = {"auto": "Auto", "force": "Force 3D", "off": "Off (2D)"}
            return (labels.get(str(payload), str(payload)), self.sbs_mode == str(payload))
        if action == "set_sbs_depth":
            return (f"{int(payload):+d}px" if int(payload) != 0 else "0px", self.sbs_depth_px == int(payload))
        if action == "close_menu":
            return ("Close Menu", False)
        return (action, False)

    def paint_eye(self, painter: QPainter, half_w: float, h: float) -> None:
        sc = self.scale_for(half_w, h)
        self.layout_eye(half_w, h)
        hit_now = self.hit_test(self.eye_x, self.eye_y, half_w, h) if self.cursor_in_view else None
        hover_key = f"{hit_now[0]}:{hit_now[1]}" if hit_now else ""

        ui_font = QFont(painter.font())
        ui_font.setPixelSize(max(11, int(round(19.0 * sc))))
        ui_font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(ui_font)

        def draw_button(action: str, payload: object, rect: QRectF) -> None:
            label, active = self._btn_label_and_active(action, payload)
            key = f"{action}:{payload}"
            hovered = (key == hover_key)
            if active:
                bg = QColor(37, 99, 235, 225) if not hovered else QColor(59, 130, 246, 240)
                border = QColor(125, 211, 252, 230)
            elif hovered:
                bg = QColor(45, 55, 72, 235)
                border = QColor(56, 189, 248, 220)
            else:
                bg = QColor(24, 30, 42, 215)
                border = QColor(100, 116, 139, 120)
            painter.setBrush(bg)
            painter.setPen(QPen(border, max(1.0, 1.4 * sc)))
            painter.drawRoundedRect(rect, 9.0 * sc, 9.0 * sc)
            painter.setPen(QColor("#f8fafc"))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, label)

        # 1. Bottom control strip
        if self.visible:
            painter.setBrush(QColor(12, 15, 22, 218))
            painter.setPen(QPen(QColor(148, 163, 184, 115), max(1.0, 1.2 * sc)))
            painter.drawRoundedRect(self._bar_rect, 14.0 * sc, 14.0 * sc)

            # Scrub track
            sr = self._scrub_rect
            track_h = 8.0 * sc
            track_y = sr.center().y() - track_h * 0.5
            track_rect = QRectF(sr.left(), track_y, sr.width(), track_h)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(51, 65, 85, 210))
            painter.drawRoundedRect(track_rect, track_h * 0.5, track_h * 0.5)

            ratio = (self.pos_ms / float(self.duration_ms)) if self.duration_ms > 0 else 0.0
            ratio = max(0.0, min(1.0, ratio))
            fill_w = sr.width() * ratio
            if fill_w > 0:
                painter.setBrush(QColor(56, 189, 248, 240))
                painter.drawRoundedRect(QRectF(sr.left(), track_y, fill_w, track_h), track_h * 0.5, track_h * 0.5)

            knob_r = (9.5 if (hover_key.startswith("scrub:") or self.scrub_dragging) else 7.5) * sc
            knob_x = sr.left() + fill_w
            painter.setBrush(QColor("#f8fafc"))
            painter.setPen(QPen(QColor(14, 165, 233), max(1.5, 2.0 * sc)))
            painter.drawEllipse(QPointF(knob_x, sr.center().y()), knob_r, knob_r)

            # Scrub hover timestamp / cue preview pill (replaces single-eye ScrubPreviewPopup)
            if self.scrub_hover_ratio is not None and self.scrub_hover_label:
                pfont = QFont(ui_font)
                pfont.setPixelSize(max(11, int(round(17.0 * sc))))
                painter.setFont(pfont)
                pfm = painter.fontMetrics()
                pw = min(sr.width(), pfm.horizontalAdvance(self.scrub_hover_label) + 28.0 * sc)
                ph = pfm.height() + 14.0 * sc
                px = sr.left() + sr.width() * self.scrub_hover_ratio - pw * 0.5
                px = max(sr.left(), min(sr.right() - pw, px))
                py = self._bar_rect.top() - ph - 10.0 * sc
                prect = QRectF(px, py, pw, ph)
                painter.setBrush(QColor(12, 15, 22, 232))
                painter.setPen(QPen(QColor(56, 189, 248, 190), max(1.0, 1.2 * sc)))
                painter.drawRoundedRect(prect, 8.0 * sc, 8.0 * sc)
                painter.setPen(QColor("#f1f5f9"))
                painter.drawText(prect, Qt.AlignmentFlag.AlignCenter, self.scrub_hover_label)
                painter.setFont(ui_font)

            # Strip buttons
            for action, payload, rect in self._hit_items:
                if self._bar_rect.contains(rect.center()):
                    draw_button(action, payload, rect)

            # Elapsed / Total time centered between left buttons and right buttons
            time_str = f"{fmt_time(self.pos_ms)} / {fmt_time(self.duration_ms)}"
            mono = QFont("monospace")
            mono.setStyleHint(QFont.StyleHint.Monospace)
            mono.setPixelSize(max(11, int(round(19.0 * sc))))
            mono.setWeight(QFont.Weight.DemiBold)
            painter.setFont(mono)
            painter.setPen(QColor("#e2e8f0"))
            time_rect = QRectF(
                self._bar_rect.left() + 410.0 * sc,
                self._bar_rect.top() + 48.0 * sc,
                max(60.0, self._bar_rect.width() - 700.0 * sc),
                50.0 * sc,
            )
            painter.drawText(time_rect, Qt.AlignmentFlag.AlignCenter, time_str)
            painter.setFont(ui_font)

        # 2. Centered dual-eye menu
        if self.menu_open and self._menu_rect.isValid():
            mr = self._menu_rect
            painter.setBrush(QColor(12, 15, 22, 238))
            painter.setPen(QPen(QColor(56, 189, 248, 180), max(1.2, 1.6 * sc)))
            painter.drawRoundedRect(mr, 16.0 * sc, 16.0 * sc)

            title_font = QFont(ui_font)
            title_font.setPixelSize(max(12, int(round(22.0 * sc))))
            painter.setFont(title_font)
            painter.setPen(QColor("#7dd3fc"))
            painter.drawText(
                QRectF(mr.left() + 24.0 * sc, mr.top() + 14.0 * sc, mr.width() - 48.0 * sc, 36.0 * sc),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                "3D SBS Controls",
            )

            painter.setFont(ui_font)
            row_labels = ("Speed", "Subtitles", "3D SBS", "3D Depth", "View")
            mpad = 24.0 * sc
            row_h = 52.0 * sc
            row_gap = 14.0 * sc
            ry = mr.top() + 62.0 * sc
            painter.setPen(QColor("#94a3b8"))
            for lbl in row_labels:
                painter.drawText(
                    QRectF(mr.left() + mpad, ry, 155.0 * sc, row_h),
                    Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                    lbl,
                )
                ry += row_h + row_gap

            for action, payload, rect in self._hit_items:
                if mr.contains(rect.center()):
                    draw_button(action, payload, rect)

        # 3. High-contrast dual-stroke software cursor
        if self.cursor_in_view and (self.visible or self.menu_open):
            cx, cy = self.eye_x, self.eye_y
            cs = max(14.0, 26.0 * sc)
            if hit_now is not None and hit_now[0] not in ("bar_bg", "menu_bg"):
                painter.setPen(QPen(QColor(56, 189, 248, 220), max(1.5, 2.0 * sc)))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(QPointF(cx, cy), 10.0 * sc, 10.0 * sc)
            poly = QPolygonF(
                [
                    QPointF(cx, cy),
                    QPointF(cx, cy + cs),
                    QPointF(cx + cs * 0.28, cy + cs * 0.74),
                    QPointF(cx + cs * 0.48, cy + cs * 1.05),
                    QPointF(cx + cs * 0.62, cy + cs * 0.97),
                    QPointF(cx + cs * 0.42, cy + cs * 0.66),
                    QPointF(cx + cs * 0.72, cy + cs * 0.64),
                ]
            )
            painter.setPen(QPen(QColor(10, 12, 18, 245), max(1.6, 2.4 * sc), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            painter.setBrush(QColor(255, 255, 255, 245))
            painter.drawPolygon(poly)

