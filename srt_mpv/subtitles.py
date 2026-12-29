"""SRT parsing, formatting, atomic writing, and ffmpeg subtitle remuxing."""
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

_SUBPROC_FLAGS = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v", ".ts", ".flv", ".wmv", ".mpg", ".mpeg"}
SRT_TIME_RE = re.compile(
    r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})"
)
TAG_RE = re.compile(r"<[^>]+>|\{[^}]+\}")

@dataclass(slots=True)
class Cue:
    start_ms: int
    end_ms: int
    text: str


def _to_ms(h: str, m: str, s: str, ms: str) -> int:
    return (int(h) * 3600 + int(m) * 60 + int(s)) * 1000 + int(ms.ljust(3, "0"))


def fmt_time(ms: int) -> str:
    sec = max(0, ms // 1000)
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def fmt_srt_time(ms: int) -> str:
    h, rem = divmod(max(0, ms), 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms_rem = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms_rem:03d}"




def parse_srt(path: Path) -> list[Cue]:
    raw = None
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            raw = path.read_text(encoding=enc)
            break
        except (UnicodeDecodeError, OSError):
            continue
    if not raw:
        return []

    cues: list[Cue] = []
    for block in re.split(r"\r?\n\s*\r?\n", raw.strip()):
        lines = block.splitlines()
        match = None
        time_idx = -1
        for i, line in enumerate(lines):
            match = SRT_TIME_RE.search(line)
            if match:
                time_idx = i
                break
        if not match:
            continue

        start_ms = _to_ms(*match.groups()[:4])
        end_ms = _to_ms(*match.groups()[4:])
        text = TAG_RE.sub("", "\n".join(lines[time_idx + 1 :]).strip()).strip()
        if text:
            cues.append(Cue(start_ms, end_ms, text))

    cues.sort(key=lambda c: c.start_ms)
    return cues


def fallback_subtitled_dir(custom_dir: Path | None = None) -> Path:
    d = (custom_dir or (Path.home() / "Videos" / "Subtitled")).expanduser()
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_srt_atomic(path: Path, cues: list[Cue]) -> None:
    blocks = [
        f"{i}\n{fmt_srt_time(c.start_ms)} --> {fmt_srt_time(c.end_ms)}\n{c.text}\n"
        for i, c in enumerate(cues, 1)
    ]
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write("\n".join(blocks))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def embed_srt_in_video(video_path: Path, srt_path: Path, output_path: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found in PATH")
    tmp_out = output_path.with_name(f"{output_path.stem}.{os.getpid()}.tmp{output_path.suffix}")
    sub_codec = "mov_text" if output_path.suffix.lower() in (".mp4", ".m4v", ".mov") else "srt"
    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-y",
        "-i",
        str(video_path),
        "-i",
        str(srt_path),
        "-map",
        "0:v?",
        "-map",
        "0:a?",
        "-map",
        "1:0",
        "-map",
        "0:s?",
        "-c",
        "copy",
        "-c:s:0",
        sub_codec,
        "-disposition:s",
        "0",
        "-disposition:s:0",
        "default",
        "-metadata:s:s:0",
        "language=eng",
        str(tmp_out),
    ]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, creationflags=_SUBPROC_FLAGS)
    if res.returncode != 0:
        tmp_out.unlink(missing_ok=True)
        raise RuntimeError(res.stderr.strip() or f"ffmpeg exited {res.returncode}")
    os.replace(tmp_out, output_path)


def export_subtitles_and_embed(
    media_path: Path,
    cues: list[Cue],
    srt_mode: str = "same_or_fallback",
    embed_mode: str = "embed_suffix",
    fallback_dir: Path | None = None,
) -> tuple[Path | None, Path | None]:
    if srt_mode == "none":
        return None, None

    if srt_mode == "always_fallback":
        target_dir = fallback_subtitled_dir(fallback_dir)
        out_srt = target_dir / f"{media_path.stem}.srt"
        write_srt_atomic(out_srt, cues)
    else:
        out_srt = media_path.with_suffix(".srt")
        try:
            write_srt_atomic(out_srt, cues)
            target_dir = media_path.parent
        except OSError:
            target_dir = fallback_subtitled_dir(fallback_dir)
            out_srt = target_dir / f"{media_path.stem}.srt"
            write_srt_atomic(out_srt, cues)

    embedded_path: Path | None = None
    if embed_mode == "embed_suffix" and media_path.suffix.lower() in VIDEO_EXTS:
        base_stem = media_path.stem.removesuffix("_subtitled")
        embedded_path = target_dir / f"{base_stem}_subtitled{media_path.suffix}"
        if embedded_path.resolve() == media_path.resolve():
            embedded_path = target_dir / f"{media_path.stem}_new{media_path.suffix}"
        embed_srt_in_video(media_path, out_srt, embedded_path)
    return out_srt, embedded_path


def find_matching_srt(media_path: Path, fallback_dir: Path | None = None) -> Path | None:
    fb = (fallback_dir or (Path.home() / "Videos" / "Subtitled")).expanduser()
    search_dirs = [media_path.parent, fb]
    stems = [media_path.stem]
    if media_path.stem.endswith("_subtitled"):
        stems.append(media_path.stem.removesuffix("_subtitled"))

    for d in search_dirs:
        if not d.is_dir():
            continue
        for stem in stems:
            direct = d / f"{stem}.srt"
            if direct.is_file():
                return direct
        targets = {s.lower() for s in stems}
        try:
            for sibling in d.iterdir():
                if sibling.is_file() and sibling.suffix.lower() == ".srt" and sibling.stem.lower() in targets:
                    return sibling
        except OSError:
            continue
    return None

