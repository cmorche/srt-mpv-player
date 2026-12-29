#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SRC="${SCRIPT_DIR}/srt_mpv_player.py"
COMPARE_SRC="${SCRIPT_DIR}/srt_mpv_compare.py"

BIN_DIR="${HOME}/.local/bin"
APP_DIR="${HOME}/.local/share/applications"
ICON_SVG_DIR="${HOME}/.local/share/icons/hicolor/scalable/apps"
ICON_PNG_DIR="${HOME}/.local/share/icons/hicolor/256x256/apps"

BIN_DEST="${BIN_DIR}/srt-mpv-player"
COMPARE_DEST="${BIN_DIR}/srt-mpv-compare"
DESKTOP_DEST="${APP_DIR}/srt-mpv-player.desktop"
ICON_SVG="${ICON_SVG_DIR}/srt-mpv-player.svg"
ICON_PNG="${ICON_PNG_DIR}/srt-mpv-player.png"

if [[ ! -f "${SRC}" ]]; then
    echo "Error: ${SRC} not found." >&2
    exit 1
fi

if ! command -v python3 >/dev/null 2>&1; then
    echo "Error: python3 is required." >&2
    exit 1
fi

echo "==> Checking syntax of srt_mpv_player.py"
python3 -m py_compile "${SRC}"
if [[ -f "${COMPARE_SRC}" ]]; then
    echo "==> Checking syntax of srt_mpv_compare.py"
    python3 -m py_compile "${COMPARE_SRC}"
fi

echo "==> Installing binary to ${BIN_DEST}"
mkdir -p "${BIN_DIR}" "${APP_DIR}" "${ICON_SVG_DIR}" "${ICON_PNG_DIR}"
install -m 755 "${SRC}" "${BIN_DEST}"
if [[ -d "${SCRIPT_DIR}/srt_mpv" ]]; then
    echo "==> Installing srt_mpv package to ${BIN_DIR}/srt_mpv"
    rm -rf "${BIN_DIR}/srt_mpv"
    cp -r "${SCRIPT_DIR}/srt_mpv" "${BIN_DIR}/srt_mpv"
fi
if [[ -f "${COMPARE_SRC}" ]]; then
    echo "==> Installing compare binary to ${COMPARE_DEST}"
    install -m 755 "${COMPARE_SRC}" "${COMPARE_DEST}"
fi
if [[ -f "${SCRIPT_DIR}/srt_mpv_live3d.py" ]]; then
    echo "==> Installing live3d launcher to ${BIN_DIR}/srt-mpv-live3d"
    cat <<EOF > "${BIN_DIR}/srt-mpv-live3d"
#!/usr/bin/env bash
exec "${SCRIPT_DIR}/.venv-live3d/bin/python" "${SCRIPT_DIR}/srt_mpv_live3d.py" "\$@"
EOF
    chmod 755 "${BIN_DIR}/srt-mpv-live3d"
fi

echo "==> Installing SVG icon to ${ICON_SVG}"
cat <<'SVG' > "${ICON_SVG}"
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">
  <rect x="12" y="12" width="232" height="232" rx="44" fill="#111827" stroke="#38bdf8" stroke-width="6"/>
  <polygon points="94,58 94,154 182,106" fill="#38bdf8"/>
  <rect x="48" y="176" width="160" height="24" rx="8" fill="#f8fafc"/>
  <rect x="64" y="210" width="128" height="8" rx="4" fill="#3b82f6"/>
</svg>
SVG

echo "==> Rendering 256x256 PNG icon to ${ICON_PNG}"
python3 - "${ICON_SVG}" "${ICON_PNG}" <<'PY'
import sys
from PyQt6.QtGui import QGuiApplication, QIcon

svg_path, png_path = sys.argv[1], sys.argv[2]
app = QGuiApplication([])
pm = QIcon(svg_path).pixmap(256, 256)
if pm.isNull() or not pm.save(png_path, "PNG"):
    print(f"Warning: failed to render {png_path} (is PyQt6 installed?)", file=sys.stderr)
    sys.exit(0)
PY

echo "==> Writing desktop entry to ${DESKTOP_DEST}"
cat <<DESKTOP > "${DESKTOP_DEST}"
[Desktop Entry]
Type=Application
Name=SRT MPV Player
Comment=Wayland libmpv VA-API player with synced SRT subtitles and live Whisper
Exec=${BIN_DEST} %f
Icon=srt-mpv-player
Terminal=false
Categories=AudioVideo;Audio;Video;Player;Qt;
MimeType=audio/mpeg;audio/flac;audio/x-flac;audio/ogg;audio/x-vorbis+ogg;audio/opus;audio/x-opus+ogg;audio/wav;audio/x-wav;audio/vnd.wave;audio/mp4;audio/aac;audio/x-m4a;audio/x-ms-wma;video/mp4;video/x-matroska;video/webm;video/quicktime;video/x-msvideo;video/mpeg;video/mp2t;video/x-flv;video/x-ms-wmv;
StartupWMClass=srt-mpv-player
DESKTOP

LIVE3D_DESKTOP_DEST="${APP_DIR}/srt-mpv-live3d.desktop"
LIVE3D_BIN_DEST="${BIN_DIR}/srt-mpv-live3d"
if [[ -f "${LIVE3D_BIN_DEST}" ]]; then
    echo "==> Writing Live 3D desktop entry to ${LIVE3D_DESKTOP_DEST}"
    cat <<DESKTOP > "${LIVE3D_DESKTOP_DEST}"
[Desktop Entry]
Type=Application
Name=SRT MPV Live 3D
Comment=Live 2D-to-3D Full-SBS preview and HEVC exporter (Depth-Anything-V2 + GLSL)
Exec=${LIVE3D_BIN_DEST} %f
Icon=srt-mpv-player
Terminal=false
Categories=AudioVideo;Video;Player;Qt;
MimeType=video/mp4;video/x-matroska;video/webm;video/quicktime;video/x-msvideo;video/mpeg;video/mp2t;video/x-flv;video/x-ms-wmv;
StartupWMClass=srt-mpv-player
DESKTOP
fi

echo "==> Refreshing desktop and icon caches"
command -v gtk-update-icon-cache >/dev/null 2>&1 && gtk-update-icon-cache -f -t "${HOME}/.local/share/icons/hicolor" >/dev/null 2>&1 || true
command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "${APP_DIR}" >/dev/null 2>&1 || true
command -v kbuildsycoca6 >/dev/null 2>&1 && kbuildsycoca6 --noincremental >/dev/null 2>&1 || true

case ":${PATH}:" in
    *":${BIN_DIR}:"*) ;;
    *) echo "Note: add ${BIN_DIR} to your PATH (e.g. export PATH=\"\$HOME/.local/bin:\$PATH\")" ;;
esac

echo "Done! Installed srt-mpv-player."
