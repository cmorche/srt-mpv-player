"""Built-in & bundled community mpv GLSL shaders and GPU scaling presets for srt-mpv-player."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class ShaderPreset:
    id: str
    label: str
    description: str
    category: str = "enhance"  # "enhance" or "scale"
    glsl: str | None = None  # inline GLSL source written to cache on demand
    bundled_file: str | None = None  # filename under srt_mpv/glsl/


_BILATERAL_DENOISE_GLSL = """//!HOOK MAIN
//!BIND HOOKED
//!DESC Fast Edge-Preserving Bilateral Denoise

const float SIGMA_S = 1.6;
const float SIGMA_R = 0.065;

vec4 hook() {
    vec4 center = HOOKED_texOff(0.0);
    vec3 c = center.rgb;
    vec3 sum = c;
    float wsum = 1.0;
    float inv2s = -0.5 / (SIGMA_S * SIGMA_S);
    float inv2r = -0.5 / (SIGMA_R * SIGMA_R);

    for (int y = -2; y <= 2; y++) {
        for (int x = -2; x <= 2; x++) {
            if (x == 0 && y == 0) continue;
            vec3 s = HOOKED_texOff(vec2(float(x), float(y))).rgb;
            vec3 d = s - c;
            float dist2 = float(x * x + y * y);
            float range2 = dot(d, d);
            float w = exp(dist2 * inv2s + range2 * inv2r);
            sum += s * w;
            wsum += w;
        }
    }
    return vec4(sum / wsum, center.a);
}
"""

_CAS_SHARPEN_GLSL = """//!HOOK MAIN
//!BIND HOOKED
//!DESC AMD FidelityFX Contrast Adaptive Sharpening (CAS)

const float SHARPNESS = 0.65;

float luma(vec3 rgb) {
    return dot(rgb, vec3(0.2126, 0.7152, 0.0722));
}

vec4 hook() {
    vec4 center = HOOKED_texOff(0.0);
    vec3 b = HOOKED_texOff(vec2( 0.0, -1.0)).rgb;
    vec3 d = HOOKED_texOff(vec2(-1.0,  0.0)).rgb;
    vec3 e = center.rgb;
    vec3 f = HOOKED_texOff(vec2( 1.0,  0.0)).rgb;
    vec3 h = HOOKED_texOff(vec2( 0.0,  1.0)).rgb;

    float lb = luma(b);
    float ld = luma(d);
    float le = luma(e);
    float lf = luma(f);
    float lh = luma(h);

    float mn = min(min(min(lb, ld), min(lf, lh)), le);
    float mx = max(max(max(lb, ld), max(lf, lh)), le);

    float amp = clamp(min(mn, 1.0 - mx) / max(mx, 1e-5), 0.0, 1.0);
    amp = sqrt(amp);

    float peak = -1.0 / mix(8.0, 5.0, clamp(SHARPNESS, 0.0, 1.0));
    float w = amp * peak;

    vec3 out_rgb = (e + (b + d + f + h) * w) / (1.0 + 4.0 * w);
    return vec4(clamp(out_rgb, 0.0, 1.0), center.a);
}
"""

_FINE_SHARPEN_GLSL = """//!HOOK MAIN
//!BIND HOOKED
//!DESC Fine Luma Edge Sharpen

const float STRENGTH = 0.55;
const float CLAMP_LIMIT = 0.10;

float luma(vec3 rgb) {
    return dot(rgb, vec3(0.2126, 0.7152, 0.0722));
}

vec4 hook() {
    vec4 center = HOOKED_texOff(0.0);
    vec3 c = center.rgb;
    float lc = luma(c);

    float blur = (
        luma(HOOKED_texOff(vec2(-1.0, -1.0)).rgb) +
        luma(HOOKED_texOff(vec2( 0.0, -1.0)).rgb) * 2.0 +
        luma(HOOKED_texOff(vec2( 1.0, -1.0)).rgb) +
        luma(HOOKED_texOff(vec2(-1.0,  0.0)).rgb) * 2.0 +
        lc * 4.0 +
        luma(HOOKED_texOff(vec2( 1.0,  0.0)).rgb) * 2.0 +
        luma(HOOKED_texOff(vec2(-1.0,  1.0)).rgb) +
        luma(HOOKED_texOff(vec2( 0.0,  1.0)).rgb) * 2.0 +
        luma(HOOKED_texOff(vec2( 1.0,  1.0)).rgb)
    ) / 16.0;

    float delta = clamp((lc - blur) * STRENGTH, -CLAMP_LIMIT, CLAMP_LIMIT);
    return vec4(clamp(c + vec3(delta), 0.0, 1.0), center.a);
}
"""

_SHADOW_LIFT_GLSL = """//!HOOK MAIN
//!BIND HOOKED
//!DESC Dark Scene Boost (Shadow Lift)

vec4 hook() {
    vec4 center = HOOKED_texOff(0.0);
    vec3 c = clamp(center.rgb, 0.0, 1.0);
    float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
    float lifted = pow(max(l, 1e-5), 0.78);
    float mask = 1.0 - smoothstep(0.18, 0.68, l);
    float target_l = mix(l, lifted, mask * 0.65);
    float ratio = target_l / max(l, 1e-4);
    vec3 out_rgb = clamp(c * min(ratio, 2.2), 0.0, 1.0);
    return vec4(out_rgb, center.a);
}
"""

_VIBRANT_COLOR_GLSL = """//!HOOK MAIN
//!BIND HOOKED
//!DESC Perceptual Vibrance & Micro-Contrast

const float VIBRANCE = 0.24;

vec4 hook() {
    vec4 center = HOOKED_texOff(0.0);
    vec3 c = clamp(center.rgb, 0.0, 1.0);
    float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
    float mx = max(c.r, max(c.g, c.b));
    float mn = min(c.r, min(c.g, c.b));
    float sat = mx - mn;
    float amt = VIBRANCE * (1.0 - clamp(sat * 1.4, 0.0, 1.0));
    vec3 vib = mix(vec3(l), c, 1.0 + amt);
    vec3 scurve = vib * vib * (3.0 - 2.0 * vib);
    vec3 out_rgb = clamp(mix(vib, scurve, 0.14), 0.0, 1.0);
    return vec4(out_rgb, center.a);
}
"""


SHADER_PRESETS: tuple[ShaderPreset, ...] = (
    # Enhance / Post-processing
    ShaderPreset(
        id="cas_sharpen",
        label="Adaptive Sharpen (CAS)",
        description="AMD FidelityFX Contrast Adaptive Sharpening — crisp detail without ringing",
        category="enhance",
        glsl=_CAS_SHARPEN_GLSL,
    ),
    ShaderPreset(
        id="fine_sharpen",
        label="Fine Sharpen (Luma)",
        description="Subtle luma-only edge sharpening for anime, text, and soft 1080p video",
        category="enhance",
        glsl=_FINE_SHARPEN_GLSL,
    ),
    ShaderPreset(
        id="bilateral_denoise",
        label="Fast Denoise (Bilateral)",
        description="Edge-preserving bilateral noise reduction for film grain and compression artifacts",
        category="enhance",
        glsl=_BILATERAL_DENOISE_GLSL,
    ),
    ShaderPreset(
        id="deband",
        label="Deband (8-bit Smoothing)",
        description="libmpv GPU debanding to remove color banding in dark gradients",
        category="enhance",
    ),
    ShaderPreset(
        id="shadow_lift",
        label="Dark Scene Boost (Shadow Lift)",
        description="Lifts crushed shadows in dark scenes without washing out highlights",
        category="enhance",
        glsl=_SHADOW_LIFT_GLSL,
    ),
    ShaderPreset(
        id="vibrant",
        label="Vibrant Color",
        description="Perceptual vibrance and subtle S-curve micro-contrast",
        category="enhance",
        glsl=_VIBRANT_COLOR_GLSL,
    ),
    # Scaling & Bundled Community Neural Shaders
    ShaderPreset(
        id="ewa_lanczossharp",
        label="EWA LanczosSharp (Built-in HQ)",
        description="libmpv elliptical weighted average LanczosSharp upscaling + Mitchell downscaling",
        category="scale",
    ),
    ShaderPreset(
        id="hq_scaling",
        label="Spline36 Scaling (Built-in)",
        description="Spline36 upscaling + Mitchell anti-ringing downscaling",
        category="scale",
    ),
    ShaderPreset(
        id="fsrcnnx",
        label="FSRCNNX x2 (Neural Upscaler)",
        description="igv FSRCNNX 8-0-4-1 neural network 2x luma upscaler (bundled)",
        category="scale",
        bundled_file="FSRCNNX_x2_8-0-4-1.glsl",
    ),
    ShaderPreset(
        id="krig_bilateral",
        label="KrigBilateral (Chroma Upscaler)",
        description="Edge-directed KrigBilateral chroma upscaler (bundled)",
        category="scale",
        bundled_file="KrigBilateral.glsl",
    ),
    ShaderPreset(
        id="ssim_downscaler",
        label="SSimDownscaler (Crisp Downscale)",
        description="Perceptual SSIM-guided anti-ringing downscaler (bundled)",
        category="scale",
        bundled_file="SSimDownscaler.glsl",
    ),
    ShaderPreset(
        id="anime4k_restore",
        label="Anime4K Restore CNN (M)",
        description="bloc97 Anime4K v4 CNN line/artifact restoration shader (bundled)",
        category="scale",
        bundled_file="Anime4K_Restore_CNN_M.glsl",
    ),
    ShaderPreset(
        id="anime4k_upscale",
        label="Anime4K Upscale x2 CNN (M)",
        description="bloc97 Anime4K v4 CNN 2x upscaler for animation (bundled)",
        category="scale",
        bundled_file="Anime4K_Upscale_CNN_x2_M.glsl",
    ),
)

SHADER_PRESET_MAP: dict[str, ShaderPreset] = {p.id: p for p in SHADER_PRESETS}
MUTUALLY_EXCLUSIVE_SCALERS: frozenset[str] = frozenset({"ewa_lanczossharp", "hq_scaling"})

# Optimal execution order for GLSL hooks:
#   restore/upscale/chroma/downscale -> denoise -> sharpen -> tone -> color
_GLSL_PIPELINE_ORDER: tuple[str, ...] = (
    "anime4k_restore",
    "anime4k_upscale",
    "fsrcnnx",
    "krig_bilateral",
    "ssim_downscaler",
    "bilateral_denoise",
    "cas_sharpen",
    "fine_sharpen",
    "shadow_lift",
    "vibrant",
)


def bundled_glsl_dir() -> Path:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        meipass = Path(getattr(sys, "_MEIPASS")) / "srt_mpv" / "glsl"
        if meipass.is_dir():
            return meipass
    return Path(__file__).resolve().parent / "glsl"


def shader_cache_dir() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", str(Path.home())))
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache")))
    d = base / "srt-mpv-player" / "shaders"
    d.mkdir(parents=True, exist_ok=True)
    return d


def materialize_glsl_shaders(
    enabled_ids: Iterable[str],
    custom_glsl_paths: Iterable[str] = (),
) -> list[str]:
    """Resolve bundled & inline GLSL hook shaders plus user custom .glsl paths in pipeline order."""
    enabled = set(enabled_ids)
    paths: list[str] = []
    cache_dir: Path | None = None
    b_dir = bundled_glsl_dir()

    for sid in _GLSL_PIPELINE_ORDER:
        if sid not in enabled:
            continue
        preset = SHADER_PRESET_MAP.get(sid)
        if preset is None:
            continue
        if preset.bundled_file:
            candidate = b_dir / preset.bundled_file
            if candidate.is_file():
                paths.append(str(candidate))
            continue
        if not preset.glsl:
            continue
        if cache_dir is None:
            cache_dir = shader_cache_dir()
        out_path = cache_dir / f"{sid}.glsl"
        try:
            if not out_path.is_file() or out_path.read_text(encoding="utf-8") != preset.glsl:
                out_path.write_text(preset.glsl, encoding="utf-8")
            paths.append(str(out_path))
        except OSError:
            continue

    seen = set(paths)
    for raw in custom_glsl_paths:
        p = Path(raw)
        if p.is_file():
            p_str = str(p.resolve())
            if p_str not in seen:
                paths.append(p_str)
                seen.add(p_str)
    return paths


def apply_shaders_to_mpv(
    player,
    enabled_ids: Iterable[str],
    custom_glsl_paths: Iterable[str] = (),
) -> None:
    """Apply the active set of GLSL shaders, custom .glsl files, and native GPU scalers to libmpv."""
    enabled = {sid for sid in enabled_ids if sid in SHADER_PRESET_MAP}
    glsl_paths = materialize_glsl_shaders(enabled, custom_glsl_paths)

    try:
        player.glsl_shaders = glsl_paths
    except Exception:
        try:
            player.command("change-list", "glsl-shaders", "set", os.pathsep.join(glsl_paths))
        except Exception:
            pass

    deband_on = "deband" in enabled
    try:
        player.deband = deband_on
        if deband_on:
            player.deband_iterations = 2
            player.deband_threshold = 48
            player.deband_range = 16
            player.deband_grain = 24
    except Exception:
        pass

    ewa_on = "ewa_lanczossharp" in enabled
    spline_on = "hq_scaling" in enabled and not ewa_on
    ssim_down = "ssim_downscaler" in enabled
    try:
        if ewa_on:
            player.scale = "ewa_lanczossharp"
            player.cscale = "ewa_lanczossharp"
            player.dscale = "mitchell"
            player.correct_downscaling = True
            player.sigmoid_upscaling = True
        elif spline_on:
            player.scale = "spline36"
            player.cscale = "spline36"
            player.dscale = "mitchell"
            player.correct_downscaling = True
            player.sigmoid_upscaling = True
        else:
            player.scale = "bilinear"
            player.cscale = "bilinear"
            player.dscale = "hermite"
            player.correct_downscaling = False
            player.sigmoid_upscaling = False
        if ssim_down:
            player.dscale = "mitchell"
            player.linear_downscaling = False
    except Exception:
        pass
