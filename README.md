# SRT MPV Player (`srt-mpv-player`)

Wayland-native PyQt6 + `libmpv` audio/video player with live GPU-accelerated Whisper transcription, automatic embedded subtitle extraction, inline SRT typo editing, fast scrub-bar thumbnail previews, metadata-free screenshots, audio waveform visualization, configurable settings/hotkeys, and MPRIS single-instance routing.

---

## Screenshots

*Sample frames rendered using [Big Buck Bunny](https://peach.blender.org/) (© Blender Foundation, CC BY 3.0).*

| Playback & Live Stats Overlay (`I`) | Live Transcript Sidebar (`T`) |
| :---: | :---: |
| ![SRT MPV Player main playback view with stats overlay](docs/screenshots/player_main.png) | ![SRT MPV Player with live Whisper transcript sidebar](docs/screenshots/player_transcript.png) |

| GPU Video Shaders Menu (`View ▸ Video Shaders`) | Settings Dialog (`Ctrl+,`) |
| :---: | :---: |
| ![Video Shaders context menu](docs/screenshots/shaders_menu.png) | ![Tabbed Settings dialog](docs/screenshots/settings_dialog.png) |

### Shader Comparison (Real `mpv --vo=gpu` Output)

Left: 480p (`CRF 28`) Big Buck Bunny upscaled to 1080p with plain bilinear (1:1 center crop, 960×540). Right: the same 480p frame upscaled live with `EWA LanczosSharp` + `FSRCNNX x2` + `KrigBilateral` + `Deband` + `CAS` (no color boost). Mean pixel delta: `3.10` (`17.0%` of pixels `>5`). *(See the [16bit.io project page](https://16bit.io/srt-mpv-player) for an interactive tabbed slider switching between `480p → 1080p (+CAS)`, `480p → 1080p (Clean)`, and `720p → 1080p (+CAS)`.)*

![Before and after shader comparison](docs/screenshots/shader_compare.png)

---

## Features

- **Hardware-accelerated playback:** `libmpv` inside an OpenGL 3.3 Core Profile `QOpenGLWidget` (`auto-copy` / `vaapi-copy` by default) with a separate transparent `SubtitleOverlay` so `QPainter` never clobbers the GL framebuffer.
- **Smart subtitle detection (no redundant transcription):**
  1. Checks for a matching external `.srt` (in the media directory or Subtitled fallback directory) first.
  2. If none exists, inspects embedded subtitle tracks: text-based tracks (`srt`, `ass`/`ssa`, `mov_text`, `webvtt`) are extracted via `ffmpeg` to a temporary directory and rendered in sync in the transcript sidebar; bitmap tracks (PGS/VobSub) fall back to native `mpv` rendering.
  3. Only invokes Whisper when no external or embedded subtitles are found (or when explicitly requested via `--force-transcribe` / right-click **Re-transcribe with Whisper**).
- **Live GPU transcription & utilization telemetry:** Streams cues from `whisper.cpp` (Vulkan, CUDA, HIP/ROCm, or SYCL) or `faster-whisper`, displaying scrub-bar transcription progress and live `% GPU` / `% CPU` utilization beside the active device in the top bar.
- **Non-destructive export & embedding:** Atomically writes `<stem>.srt` next to the media (falling back to `~/Videos/Subtitled/` if read-only) and optionally remuxes video files into `<stem>_subtitled.<ext>` with the generated track marked `default`, leaving originals untouched.
- **Inline transcript editor & scroll lock:** Double-click any cue (or press `F2`) to fix typos in-place with automatic `.srt` saving, `Ctrl+Z` / `Ctrl+Shift+Z` (`Ctrl+Y`) undo/redo, and debounced auto-remuxing for edited embedded subtitles. Scrolling the sidebar away from the current timestamp locks auto-scroll so playback won't snap you back; clicking a cue or scrolling back to the active line resumes follow mode.
- **Drag-and-drop media & `.srt` files:** Drop audio/video files anywhere on the window (including the OpenGL render surface and sidebar) to open them. Drop an external `.srt` file onto a playing file to swap subtitles immediately, or drop media + `.srt` together.
- **Fast scrub-bar hover previews:** Coalesced `ffmpeg` keyframe thumbnails (`scale=240:-2:flags=fast_bilinear`, 160-entry LRU cache) paired with the hovered timestamp and matching subtitle line.
- **Metadata-free, native-resolution screenshots:** Middle-click (3-finger tap) or press `S` to save stripped PNGs (`shot_YYYYMMDD_HHMMSS_mmm.png`) to your configured Screenshots directory and copy straight to the clipboard (toggleable). Video screenshots match the source video's native resolution; audio-only files render clean quote cards (default `1920x1080`). Ancillary PNG chunks (`tEXt`, `zTXt`, `iTXt`, `eXIf`, `tIME`) are stripped on save.
- **Audio waveform background:** Extracts a lightweight 1000 Hz mono peak envelope via `ffmpeg` for audio-only files and renders it behind both the scrub bar and the centered subtitle view (toggleable).
- **Settings menu (`Right-click → Settings...` / `Ctrl+,`):** Configure hotkeys (with live filter and duplicate conflict highlighting), export behavior, Screenshots/Subtitled directories, playback/seek steps, `hwdec`, privacy toggles, and Whisper engine/model/language defaults—persisted across sessions via `QSettings`.
- **Minimal MPC-HC / Qute Theater UI:** Slim transport bar with frame-by-frame stepping (`Ctrl+Left` / `Ctrl+Right`), A/B loop markers (`[` / `]` / `L`), wedge volume slider, Wayland `startSystemMove()` window dragging, borderless fullscreen with auto-hide controls, KWin Wayland keep-on-top while playing, custom hicolor icon, and MPRIS single-instance `OpenUri` routing.

---

## Prerequisites

- **OS / Display:** Linux Wayland compositor (tested on KDE Plasma Wayland; X11 fallback supported for keep-on-top).
- **Runtime:** Python 3.11+, PyQt6 (`QtDBus`, `QtOpenGLWidgets`), `libmpv` (`mpv-libs` / `libmpv2`), `python-mpv`, `ffmpeg` + `ffprobe`, and GPU user-space drivers (Mesa VA-API / Vulkan `radv` / `anv`, or NVIDIA drivers).
- **Build tools (for `whisper.cpp`):** `git`, `cmake`, C/C++ compiler (`gcc`/`g++` or `clang`), plus the GPU SDK/headers for your chosen backend.
- **Optional:** `exiftool` (for verifying stripped PNG metadata).

---

## Fresh Computer Setup

### 1. Install System Dependencies & `python-mpv`

**Fedora:**
```bash
sudo dnf install -y python3-pyqt6 mpv-libs ffmpeg vulkan-loader mesa-vulkan-drivers git cmake gcc-c++
pip install --user --break-system-packages python-mpv
```

**Arch / CachyOS:**
```bash
sudo pacman -S --needed python-pyqt6 mpv ffmpeg vulkan-icd-loader python-mpv git cmake base-devel
```

**Debian / Ubuntu:**
```bash
sudo apt update && sudo apt install -y python3-pyqt6 libmpv2 ffmpeg libvulkan1 git cmake build-essential python3-pip
pip install --user --break-system-packages python-mpv
```

---

### 2. Compile `whisper.cpp` with GPU Acceleration

`whisper.cpp` GPU acceleration is selected at compile time. Clone the repository first:

```bash
git clone [https://github.com/ggml-org/whisper.cpp](https://github.com/ggml-org/whisper.cpp) ~/whisper.cpp
cd ~/whisper.cpp
```

#### GPU Backend & Utilization Support Matrix

| GPU Vendor | Recommended `whisper.cpp` Build | Detected Backend | Live Utilization Source |
|---|---|---|---|
| **AMD** | Vulkan (`-DGGML_VULKAN=ON`) or HIP/ROCm (`-DGGML_HIP=ON`) | `Vulkan` / `ROCm` | `/sys/class/drm/card*/device/gpu_busy_percent` |
| **NVIDIA** | CUDA (`-DGGML_CUDA=ON`) or Vulkan (`-DGGML_VULKAN=ON`) | `CUDA` / `Vulkan` | `nvidia-smi --query-gpu=utilization.gpu` |
| **Intel** | Vulkan (`-DGGML_VULKAN=ON`) or SYCL (`-DGGML_SYCL=ON`) | `Vulkan` / `SYCL` | `/proc/<pid>/fdinfo/*` (`i915` / `xe` DRM engine) |
| **CPU** | Default or `--device cpu` (`-ng`) | `whisper.cpp (CPU)` | `/proc/stat` delta |

Choose the build matching your GPU:

- **AMD GPU — Vulkan (recommended for RDNA/Mesa; coexists cleanly with VA-API playback):**
  ```bash
  # Fedora: sudo dnf install -y vulkan-headers vulkan-loader-devel glslc
  # Arch/CachyOS: sudo pacman -S --needed vulkan-headers shaderc
  # Debian/Ubuntu: sudo apt install -y libvulkan-dev glslc
  cmake -B build -DGGML_VULKAN=ON
  cmake --build build -j --config Release
  ```
- **AMD GPU — ROCm / HIP:**
  ```bash
  # Replace gfx1100 with your GPU's target (check via rocminfo)
  cmake -B build -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100
  cmake --build build -j --config Release
  ```
- **NVIDIA GPU — CUDA (fastest on RTX/GTX cards):**
  ```bash
  # Requires CUDA Toolkit (nvcc)
  cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native
  cmake --build build -j --config Release
  ```
- **NVIDIA GPU — Vulkan:**
  ```bash
  cmake -B build -DGGML_VULKAN=ON
  cmake --build build -j --config Release
  ```
- **Intel GPU — Vulkan (Arc / Iris Xe):**
  ```bash
  cmake -B build -DGGML_VULKAN=ON
  cmake --build build -j --config Release
  ```
- **Intel GPU — SYCL (oneAPI):**
  ```bash
  source /opt/intel/oneapi/setvars.sh
  cmake -B build -DGGML_SYCL=ON -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx
  cmake --build build -j --config Release
  ```

Download a GGML model (e.g., `small` for speed or `large-v3-turbo` for accuracy):
```bash
bash ./models/download-ggml-model.sh small
```

`srt-mpv-player` automatically detects `~/whisper.cpp/build/bin/whisper-cli` and `~/whisper.cpp/models/ggml-<model>.bin`.

---

### 3. Install Binary, Custom Icon & Desktop Entry

Clone this repository and run the included installer:

```bash
git clone [https://github.com/cmorche/srt-mpv-player.git](https://github.com/cmorche/srt-mpv-player.git)
cd srt-mpv-player
./install.sh
```

On a headless machine without a display server, render the PNG icon offscreen:
```bash
QT_QPA_PLATFORM=offscreen ./install.sh
```

Ensure `~/.local/bin` is on your `PATH` (add `export PATH="$HOME/.local/bin:$PATH"` to `~/.bashrc` or `~/.zshrc` if needed).

---

## Default Hotkeys & Mouse Controls

All keyboard shortcuts below can be remapped via **Right-click → Settings… (`Ctrl+,`) → Hotkeys**.

| Input | Action |
|---|---|
| `Left-click` video / `Space` | Play / Pause |
| `Left-drag` video | Move window (Wayland `startSystemMove`) |
| `Drag & drop` media / `.srt` | Open media file or load dropped `.srt` onto current media |
| `Right-click` video | Context menu (Open, Fullscreen, Subtitles, Tracks, Waveform, Burn-in, Clipboard, Screenshot, Settings) |
| `Middle-click` / 3-finger tap / `S` | Save metadata-free PNG screenshot (+ clipboard) |
| `2-finger swipe` (H / V) | Scrub timeline / Adjust volume |
| `Left` / `Right` | Seek backward / forward (default ±5 s, configurable) |
| `Ctrl+Left` / `Ctrl+Right` | Step backward / forward 1 frame |
| `Alt+Left` / `Alt+Right` | Jump to previous / next subtitle cue |
| `Double-click` cue / `F2` | Edit cue inline (auto-saves `.srt`, auto-remuxes edited embedded subs) |
| `Ctrl+Z` / `Ctrl+Shift+Z` (`Ctrl+Y`) | Undo / Redo inline SRT edits |
| `F` / `Esc` (`C` in fullscreen) | Toggle / Exit fullscreen (peek controls) |
| `V` / `T` / `M` / `K` / `L` | Subtitles / Sidebar / Mute / Keep-on-top / A-B loop |
| `Z` / `X` / `[` / `]` / `=` (`+`) / `-` | Sub offset (default ±100 ms) / Speed / Subtitle font size |
| `Ctrl+O` / `Ctrl+F` / `Ctrl+C` / `Ctrl+,` | Open file / Filter transcript / Copy active subtitle / Settings |

---

## CLI Flags & Environment Variables

CLI flags override saved Settings for the current launch without overwriting your persisted preferences:

```bash
srt-mpv-player video.mp4 --model large-v3-turbo --device vulkan --force-transcribe
srt-mpv-player video.mkv --device cuda --hwdec vulkan-copy
srt-mpv-player audio.flac --audio-shot-size 1280x720
srt-mpv-player video.mp4 --hwdec no --new-instance
```

- `WHISPER_CPP_CLI`: Override path to `whisper-cli`.
- `WHISPER_CPP_MODELS`: Override directory containing `ggml-*.bin` models.

---

## Verification

- **Confirm native video screenshot resolution:**
  ```bash
  ffprobe -v error -select_streams v:0 -show_entries stream=width,height -of csv=p=0 /path/to/video.mp4
  ffprobe -v error -select_streams v:0 -show_entries stream=width,height -of csv=p=0 ~/Pictures/Screenshots/shot_*.png
  ```
- **Confirm PNG metadata stripping:**
  ```bash
  exiftool ~/Pictures/Screenshots/shot_*.png
  ```
- **Confirm MPRIS single-instance registration:**
  ```bash
  playerctl -p srt_mpv_player status
  ```
