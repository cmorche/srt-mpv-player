"""HDR10, HDR10+, HLG, and Dolby Vision detection and libmpv configuration helpers."""

from __future__ import annotations

HDR_MODES: tuple[tuple[str, str], ...] = (
    ("auto", "Auto (Tone-Map HDR → SDR)"),
    ("passthrough", "HDR Passthrough (Native 10-bit Hints)"),
    ("sdr", "Force SDR Tone-Mapping"),
)

TONE_MAPPING_CURVES: tuple[tuple[str, str], ...] = (
    ("bt.2390", "BT.2390 (Recommended)"),
    ("spline", "Spline (Smooth Highlights)"),
    ("st2094-40", "ST 2094-40 (HDR10+ Dynamic)"),
    ("st2094-10", "ST 2094-10 (Dolby Vision-like)"),
    ("bt.2446a", "BT.2446a (ITU Broadcast)"),
    ("hable", "Hable (Filmic)"),
    ("mobius", "Mobius"),
    ("reinhard", "Reinhard"),
    ("clip", "Clip (Hard)"),
)

TARGET_PEAK_PRESETS: tuple[tuple[int | str, str], ...] = (
    ("auto", "Auto"),
    (100, "100 nits (Standard SDR)"),
    (203, "203 nits (ITU Reference)"),
    (400, "400 nits (DisplayHDR 400)"),
    (600, "600 nits (DisplayHDR 600)"),
    (1000, "1000 nits (HDR10 / OLED)"),
    (1500, "1500 nits (Bright OLED)"),
    (4000, "4000 nits (Mastering)"),
)

HDR_SCREENSHOT_MODES: tuple[tuple[str, str], ...] = (
    ("tone_mapped", "Tone-Mapped SDR (Best for Sharing)"),
    ("native_hdr", "Native HDR (16-bit PNG w/ cICP)"),
)

_HDR_GAMMAS = frozenset({"pq", "smpte2084", "hlg", "arib-std-b67", "v-log", "s-log1", "s-log2"})


def detect_hdr_format(player) -> str:
    """Return a concise HDR badge string (e.g. 'DoVi P8.1', 'HDR10+', 'HDR10', 'HLG') or '' for SDR."""
    try:
        vp = player.video_params or {}
    except Exception:
        return ""
    if not isinstance(vp, dict) or not vp:
        return ""

    colormatrix = str(vp.get("colormatrix") or "").lower()
    gamma = str(vp.get("gamma") or vp.get("transfer") or "").lower()
    primaries = str(vp.get("primaries") or "").lower()
    dovi_profile = vp.get("dovi-profile")
    try:
        sig_peak = float(vp.get("sig-peak") or 0.0)
    except (TypeError, ValueError):
        sig_peak = 0.0

    # 1. Dolby Vision (Profile 5 IPT-PQ-C2, Profile 7 FEL/MEL, Profile 8.1/8.4)
    if "dolbyvision" in colormatrix or dovi_profile is not None:
        if dovi_profile is not None:
            return f"DoVi P{dovi_profile}"
        return "DoVi"

    # 2. HLG (Hybrid Log-Gamma / broadcast HDR)
    if gamma in ("hlg", "arib-std-b67"):
        return "HLG"

    # 3. HDR10+ (dynamic scene-max metadata) vs HDR10 (PQ / ST.2084)
    if gamma in ("pq", "smpte2084") or (primaries == "bt.2020" and sig_peak > 1.2):
        has_dynamic = any(vp.get(k) is not None for k in ("scene-max-r", "scene-max-g", "scene-max-b", "scene-avg"))
        if has_dynamic:
            return "HDR10+"
        return "HDR10"

    if gamma in _HDR_GAMMAS:
        return gamma.upper()
    return ""


def is_hdr_badge(badge: str) -> bool:
    return bool(badge)


def apply_hdr_to_mpv(
    player,
    hdr_mode: str = "auto",
    tone_mapping: str = "bt.2390",
    target_peak: int | str = "auto",
    *,
    hdr_badge: str = "",
) -> None:
    """Configure libmpv / libplacebo HDR10, HDR10+, HLG, and Dolby Vision playback + screenshots."""
    mode = hdr_mode if hdr_mode in ("auto", "passthrough", "sdr") else "auto"
    tm = tone_mapping if any(k == tone_mapping for k, _ in TONE_MAPPING_CURVES) else "bt.2390"

    if isinstance(target_peak, str) and target_peak.isdigit():
        peak_val: int | str = max(10, min(10000, int(target_peak)))
    elif isinstance(target_peak, int):
        peak_val = max(10, min(10000, target_peak))
    else:
        peak_val = "auto"

    # Always enable high-bit-depth & colorspace-tagged screenshots so native HDR PNGs are accurate
    for opt, val in (
        ("screenshot_high_bit_depth", True),
        ("screenshot_tag_colorspace", True),
        ("hdr_compute_peak", "auto"),
    ):
        try:
            setattr(player, opt, val)
        except Exception:
            pass

    if mode == "passthrough":
        is_hlg = hdr_badge.upper() == "HLG"
        opts = {
            "target_colorspace_hint": "yes",
            "target_prim": "bt.2020",
            "target_trc": "hlg" if is_hlg else "pq",
            "target_peak": peak_val,
            "tone_mapping": tm,
            "gamut_mapping_mode": "perceptual",
        }
    else:
        # Tone-mapped SDR output (safe for QOpenGLWidget RGBA8, XR glasses, and SDR monitors)
        opts = {
            "target_colorspace_hint": "no",
            "target_prim": "auto",
            "target_trc": "auto",
            "target_peak": peak_val,
            "tone_mapping": tm,
            "gamut_mapping_mode": "perceptual",
        }

    for opt, val in opts.items():
        try:
            setattr(player, opt, val)
        except Exception:
            pass
