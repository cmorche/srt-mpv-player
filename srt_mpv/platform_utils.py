"""Cross-platform advisory locking and GPU/CPU utilization monitoring."""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

try:
    import fcntl
except ImportError:
    fcntl = None  # Windows

try:
    import msvcrt
except ImportError:
    msvcrt = None

_SUBPROC_FLAGS = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0

class TranscriptionLock:
    """Cross-instance advisory lock so only one Whisper job runs at a time."""

    def __init__(self) -> None:
        runtime_dir = os.environ.get("XDG_RUNTIME_DIR")
        uid_or_user = os.getuid() if hasattr(os, "getuid") else (os.environ.get("USERNAME") or "user")
        base = Path(runtime_dir) if runtime_dir else (Path(tempfile.gettempdir()) / f"srt-mpv-player-{uid_or_user}")
        base.mkdir(parents=True, exist_ok=True)
        self.path = base / "whisper-transcribe.lock"
        self._fd: int | None = None

    @staticmethod
    def _lock_fd(fd: int) -> None:
        if fcntl is not None:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        elif msvcrt is not None:
            if os.fstat(fd).st_size == 0:
                os.write(fd, b" ")
            os.lseek(fd, 0, os.SEEK_SET)
            try:
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise BlockingIOError from exc

    @staticmethod
    def _unlock_fd(fd: int) -> None:
        if fcntl is not None:
            fcntl.flock(fd, fcntl.LOCK_UN)
        elif msvcrt is not None:
            os.lseek(fd, 0, os.SEEK_SET)
            try:
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            except OSError:
                pass

    def try_acquire(self) -> bool:
        if self._fd is not None:
            return True
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o660)
        try:
            self._lock_fd(fd)
        except BlockingIOError:
            os.close(fd)
            return False
        except OSError:
            os.close(fd)
            raise
        os.lseek(fd, 0, os.SEEK_SET)
        os.ftruncate(fd, 0)
        os.write(fd, f"{os.getpid()}\n".encode("ascii"))
        self._fd = fd
        return True

    def release(self) -> None:
        if self._fd is None:
            return
        try:
            self._unlock_fd(self._fd)
            os.lseek(self._fd, 0, os.SEEK_SET)
            os.ftruncate(self._fd, 0)
        finally:
            os.close(self._fd)
            self._fd = None

    def active_pid(self) -> int | None:
        if self._fd is not None:
            return os.getpid()
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o660)
        try:
            try:
                self._lock_fd(fd)
            except BlockingIOError:
                os.lseek(fd, 0, os.SEEK_SET)
                raw = os.read(fd, 32).decode("ascii", errors="ignore").strip()
                return int(raw) if raw.isdigit() else -1
            self._unlock_fd(fd)
            return None
        finally:
            os.close(fd)




def infer_gpu_vendor(text: str) -> str:
    low = text.lower()
    if any(k in low for k in ("nvidia", "geforce", "rtx", "gtx", "quadro", "tesla", "cuda")):
        return "nvidia"
    if any(k in low for k in ("amd", "radeon", "rocm", "hip", "radv")):
        return "amd"
    if any(k in low for k in ("intel", "arc", "iris", "uhd", "sycl", "anv")):
        return "intel"
    if "cpu" in low:
        return "cpu"
    return "auto"


class ResourceMonitor:
    """Reads live GPU (AMD sysfs, NVIDIA nvidia-smi, Intel DRM fdinfo) or CPU % with zero external deps."""

    def __init__(self) -> None:
        self._prev_cpu: tuple[int, int] | None = None
        self._prev_fdinfo_ns: tuple[int, float] | None = None
        self._prev_fdinfo_cyc: tuple[int, int] | None = None
        self._nvidia_smi = shutil.which("nvidia-smi")
        self._amd_busy_path = self._find_amd_busy_path()

    @staticmethod
    def _find_amd_busy_path() -> Path | None:
        drm = Path("/sys/class/drm")
        if not drm.is_dir():
            return None
        for card in sorted(drm.glob("card[0-9]*")):
            dev = card / "device"
            busy = dev / "gpu_busy_percent"
            vendor = dev / "vendor"
            if not busy.is_file():
                continue
            try:
                if vendor.is_file() and vendor.read_text().strip().lower() == "0x1002":
                    return busy
            except OSError:
                continue
        return None

    def _sample_cpu(self) -> int | None:
        try:
            line = Path("/proc/stat").read_text(encoding="ascii").splitlines()[0]
            parts = [int(x) for x in line.split()[1:9]]
            idle = parts[3] + (parts[4] if len(parts) > 4 else 0)
            total = sum(parts)
        except (OSError, ValueError, IndexError):
            return None
        prev = self._prev_cpu
        self._prev_cpu = (idle, total)
        if prev is None:
            return None
        dt = total - prev[1]
        if dt <= 0:
            return None
        di = idle - prev[0]
        return max(0, min(100, int(round((1.0 - di / dt) * 100.0))))

    def _sample_amd(self) -> int | None:
        if self._amd_busy_path is None:
            return None
        try:
            val = int(self._amd_busy_path.read_text(encoding="ascii").strip())
            return max(0, min(100, val))
        except (OSError, ValueError):
            return None

    def _sample_nvidia(self) -> int | None:
        if not self._nvidia_smi:
            return None
        try:
            res = subprocess.run(
                [self._nvidia_smi, "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=0.45,
                creationflags=_SUBPROC_FLAGS,
            )
            if res.returncode == 0 and res.stdout.strip():
                vals = [int(x.strip()) for x in res.stdout.strip().splitlines() if x.strip().isdigit()]
                if vals:
                    return max(0, min(100, max(vals)))
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
        return None

    def _sample_intel_fdinfo(self, pid: int | None) -> int | None:
        if pid is None:
            return None
        fdinfo_dir = Path(f"/proc/{pid}/fdinfo")
        if not fdinfo_dir.is_dir():
            return None

        total_ns = 0
        found_ns = False
        busy_cyc = 0
        tot_cyc = 0
        found_cyc = False

        try:
            entries = list(fdinfo_dir.iterdir())
        except OSError:
            return None

        for entry in entries:
            try:
                txt = entry.read_text(encoding="ascii", errors="ignore")
            except OSError:
                continue
            if "drm-driver:" not in txt:
                continue
            if "drm-driver:\ti915" not in txt and "drm-driver:\txe" not in txt and "i915" not in txt and "xe" not in txt:
                continue
            for line in txt.splitlines():
                if line.startswith(("drm-engine-render:", "drm-engine-compute:")):
                    m = re.search(r"(\d+)\s*ns", line)
                    if m:
                        total_ns += int(m.group(1))
                        found_ns = True
                elif line.startswith(("drm-cycles-rcs:", "drm-cycles-ccs:")):
                    m = re.search(r"(\d+)", line.split(":", 1)[1])
                    if m:
                        busy_cyc += int(m.group(1))
                        found_cyc = True
                elif line.startswith(("drm-total-cycles-rcs:", "drm-total-cycles-ccs:")):
                    m = re.search(r"(\d+)", line.split(":", 1)[1])
                    if m:
                        tot_cyc += int(m.group(1))

        if found_cyc and tot_cyc > 0:
            prev = self._prev_fdinfo_cyc
            self._prev_fdinfo_cyc = (busy_cyc, tot_cyc)
            if prev is not None and tot_cyc > prev[1]:
                db = max(0, busy_cyc - prev[0])
                dt = tot_cyc - prev[1]
                return max(0, min(100, int(round((db / dt) * 100.0))))
            return None

        if found_ns:
            now = time.monotonic()
            prev_ns = self._prev_fdinfo_ns
            self._prev_fdinfo_ns = (total_ns, now)
            if prev_ns is not None and now > prev_ns[1]:
                dns = max(0, total_ns - prev_ns[0])
                dt_ns = (now - prev_ns[1]) * 1e9
                return max(0, min(100, int(round((dns / dt_ns) * 100.0))))
            return None

        return None

    def sample(self, vendor_hint: str, pid: int | None = None) -> str:
        if vendor_hint == "cpu":
            pct = self._sample_cpu()
            return f"{pct}% CPU" if pct is not None else ""

        order = {
            "amd": ("amd", "cpu"),
            "nvidia": ("nvidia", "cpu"),
            "intel": ("intel", "cpu"),
        }.get(vendor_hint, ("amd", "nvidia", "intel", "cpu"))

        for kind in order:
            if kind == "amd":
                pct = self._sample_amd()
                if pct is not None:
                    return f"{pct}% GPU"
            elif kind == "nvidia":
                pct = self._sample_nvidia()
                if pct is not None:
                    return f"{pct}% GPU"
            elif kind == "intel":
                pct = self._sample_intel_fdinfo(pid)
                if pct is not None:
                    return f"{pct}% GPU"
            elif kind == "cpu":
                pct = self._sample_cpu()
                if pct is not None:
                    return f"{pct}% CPU"
        return ""


