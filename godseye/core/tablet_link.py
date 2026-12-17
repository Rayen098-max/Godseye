"""
USB Tablet Mirror Link (ADB + headless scrcpy-server -> PyAV H.264 in-memory decoder).
Never calls per-frame `adb exec-out screencap` (~2.1s/call). Never writes video files.
"""
import glob
import os
import random
import re
import shutil
import socket
import subprocess
import threading
import time
from typing import Any, Dict, Optional, Tuple
import numpy as np


def find_adb_cmd() -> Optional[str]:
    env_adb = os.getenv("ADB_CMD", "").strip()
    local_app = os.environ.get("LOCALAPPDATA", "")
    winget_adbs = glob.glob(os.path.join(local_app, "Microsoft", "WinGet", "Packages", "Genymobile.scrcpy*", "**", "adb.exe"), recursive=True) if local_app else []
    candidates = [
        env_adb,
        r"C:\platform-tools\adb.exe",
        shutil.which("adb") or "",
        *winget_adbs,
    ]
    for c in candidates:
        if c and os.path.isfile(c):
            return c
    return None


def find_scrcpy_server() -> Tuple[Optional[str], str]:
    env_srv = os.getenv("SCRCPY_SERVER", "").strip()
    local_app = os.environ.get("LOCALAPPDATA", "")
    winget_srvs = glob.glob(os.path.join(local_app, "Microsoft", "WinGet", "Packages", "Genymobile.scrcpy*", "**", "scrcpy-server"), recursive=True) if local_app else []
    exe = shutil.which("scrcpy")
    sibling_srv = os.path.join(os.path.dirname(exe), "scrcpy-server") if exe else ""

    srv_path = next((p for p in [env_srv, sibling_srv, *winget_srvs] if p and os.path.isfile(p)), None)
    ver = os.getenv("SCRCPY_VERSION", "").strip()
    if not ver and srv_path:
        scrcpy_exe = os.path.join(os.path.dirname(srv_path), "scrcpy.exe")
        if os.path.isfile(scrcpy_exe):
            try:
                out = subprocess.check_output([scrcpy_exe, "--version"], text=True, timeout=4, stderr=subprocess.STDOUT)
                m = re.search(r"scrcpy\s+([0-9]+\.[0-9]+(?:\.[0-9]+)?)", out)
                if m:
                    ver = m.group(1)
            except Exception:
                pass
    return srv_path, (ver or "5.0.1")


class TabletLink:
    """Manages an ADB + headless scrcpy-server USB mirror session."""

    def __init__(
        self,
        serial: Optional[str] = None,
        max_width: int = 1920,
        max_fps: int = 15,
        bit_rate: int = 8_000_000,
    ):
        self.serial = serial
        self.max_width = int(max_width)
        self.max_fps = int(max_fps)
        self.bit_rate = int(bit_rate)

        self.adb_cmd = find_adb_cmd()
        self.server_path, self.server_version = find_scrcpy_server()

        self._lock = threading.Lock()
        self._latest_bgr: Optional[np.ndarray] = None
        self._latest_wall_ts: float = 0.0
        self._frame_times: list[float] = []
        self._decode_time_sec: float = 0.0
        self._connected: bool = False
        self._stop_event = threading.Event()
        self._reader_thread: Optional[threading.Thread] = None
        self._server_proc: Optional[subprocess.Popen] = None
        self._sock: Optional[socket.socket] = None
        self._port: int = 27183
        self._last_error: str = ""

    def _adb_args(self, *args: str) -> list[str]:
        if not self.adb_cmd:
            raise FileNotFoundError("adb.exe not found; install Android platform-tools or set ADB_CMD.")
        base = [self.adb_cmd]
        if self.serial:
            base.extend(["-s", self.serial])
        base.extend(args)
        return base

    def _adb_run(self, *args: str, timeout: float = 8.0) -> subprocess.CompletedProcess:
        return subprocess.run(self._adb_args(*args), capture_output=True, text=True, timeout=timeout)

    def adb_state(self) -> str:
        try:
            cp = self._adb_run("get-state", timeout=3.0)
            out = (cp.stdout or "").strip()
            return out if cp.returncode == 0 and out else "disconnected"
        except Exception as e:
            self._last_error = str(e)
            return "disconnected"

    def connect(self, stay_awake: bool = True) -> bool:
        if self.adb_state() != "device":
            self._connected = False
            self._last_error = "No USB ADB device attached"
            return False

        if stay_awake:
            self._adb_run("shell", "svc", "power", "stayon", "usb", timeout=5.0)

        if not self.server_path:
            self._last_error = "scrcpy-server binary not found"
            return False

        self.disconnect()
        self._stop_event.clear()

        scid = f"{random.randint(0x10000000, 0x7FFFFFFF):08x}"
        self._port = random.randint(27183, 27299)
        self._adb_run("push", self.server_path, "/data/local/tmp/scrcpy-server.jar", timeout=15.0)
        self._adb_run("forward", f"tcp:{self._port}", f"localabstract:scrcpy_{scid}", timeout=5.0)

        srv_cmd = self._adb_args(
            "shell",
            f"CLASSPATH=/data/local/tmp/scrcpy-server.jar app_process / com.genymobile.scrcpy.Server "
            f"{self.server_version} scid={scid} log_level=info max_size={self.max_width} "
            f"max_fps={self.max_fps} video_bit_rate={self.bit_rate} video_codec=h264 "
            f"audio=false control=false tunnel_forward=true send_frame_meta=false raw_stream=true",
        )
        self._server_proc = subprocess.Popen(srv_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

        # Retry local TCP connect until server socket binds
        sock = None
        for _ in range(25):
            if self._stop_event.is_set():
                break
            try:
                s = socket.create_connection(("127.0.0.1", self._port), timeout=2.0)
                sock = s
                break
            except OSError:
                time.sleep(0.15)

        if sock is None:
            self._last_error = "Failed to connect to scrcpy-server TCP stream"
            self.disconnect()
            return False

        self._sock = sock
        self._connected = True
        self._last_error = ""
        self._reader_thread = threading.Thread(target=self._decode_loop, daemon=True)
        self._reader_thread.start()
        return True

    def _decode_loop(self) -> None:
        import av

        codec = av.CodecContext.create("h264", "r")
        try:
            while not self._stop_event.is_set() and self._sock is not None:
                try:
                    chunk = self._sock.recv(65536)
                except socket.timeout:
                    continue
                if not chunk:
                    self._last_error = "scrcpy H.264 stream ended (USB/server disconnected)"
                    self._connected = False
                    break
                t0 = time.perf_counter()
                for pkt in codec.parse(chunk):
                    for frame in codec.decode(pkt):
                        bgr = frame.to_ndarray(format="bgr24")
                        now = time.time()
                        with self._lock:
                            self._latest_bgr = bgr
                            self._latest_wall_ts = now
                            self._frame_times = [t for t in self._frame_times if now - t <= 5.0] + [now]
                self._decode_time_sec += time.perf_counter() - t0
        except Exception as e:
            self._last_error = f"Mirror decode error: {e}"
            self._connected = False

    def inject_frame(self, bgr: np.ndarray, wall_ts: Optional[float] = None) -> None:
        """Test/benchmark hook: injects an in-memory frame without USB hardware."""
        now = wall_ts if wall_ts is not None else time.time()
        with self._lock:
            self._latest_bgr = bgr
            self._latest_wall_ts = now
            self._frame_times = [t for t in self._frame_times if now - t <= 5.0] + [now]
            self._connected = True

    def latest_frame(self) -> Optional[Tuple[np.ndarray, float]]:
        with self._lock:
            if self._latest_bgr is None:
                return None
            return self._latest_bgr.copy(), self._latest_wall_ts

    def mirror_fps(self) -> float:
        now = time.time()
        with self._lock:
            recent = [t for t in self._frame_times if now - t <= 5.0]
            return round(len(recent) / 5.0, 2)

    def is_alive(self, max_age_sec: float = 4.0) -> bool:
        with self._lock:
            if not self._connected:
                return False
            if self._latest_wall_ts <= 0:
                return False
            return (time.time() - self._latest_wall_ts) <= max_age_sec

    def tap(self, x: int, y: int) -> bool:
        try:
            cp = self._adb_run("shell", "input", "tap", str(int(x)), str(int(y)), timeout=4.0)
            return cp.returncode == 0
        except Exception as e:
            self._last_error = str(e)
            return False

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 250) -> bool:
        try:
            cp = self._adb_run(
                "shell", "input", "swipe", str(int(x1)), str(int(y1)), str(int(x2)), str(int(y2)), str(int(duration_ms)),
                timeout=4.0,
            )
            return cp.returncode == 0
        except Exception as e:
            self._last_error = str(e)
            return False

    def keyevent(self, keycode: str) -> bool:
        try:
            cp = self._adb_run("shell", "input", "keyevent", str(keycode), timeout=4.0)
            return cp.returncode == 0
        except Exception as e:
            self._last_error = str(e)
            return False

    def foreground_package(self) -> str:
        try:
            cp = self._adb_run("shell", "dumpsys", "window", "windows", timeout=4.0)
            for line in (cp.stdout or "").splitlines():
                if "mCurrentFocus" in line or "mFocusedApp" in line:
                    m = re.search(r"([a-zA-Z0-9_.]+)/[a-zA-Z0-9_.]+", line)
                    if m:
                        return m.group(1)
        except Exception:
            pass
        return ""

    def launch_app(self, package: str, activity: Optional[str] = None) -> bool:
        if not package:
            return False
        try:
            if activity:
                cp = self._adb_run("shell", "am", "start", "-n", f"{package}/{activity}", timeout=6.0)
            else:
                cp = self._adb_run("shell", "monkey", "-p", package, "-c", "android.intent.category.LAUNCHER", "1", timeout=6.0)
            return cp.returncode == 0
        except Exception:
            return False

    def force_stop_app(self, package: str) -> bool:
        if not package:
            return False
        try:
            cp = self._adb_run("shell", "am", "force-stop", package, timeout=5.0)
            return cp.returncode == 0
        except Exception:
            return False

    def device_telemetry(self) -> Dict[str, Any]:
        state = self.adb_state()
        battery_pct = None
        temp_c = None
        if state == "device":
            try:
                cp = self._adb_run("shell", "dumpsys", "battery", timeout=3.0)
                for line in (cp.stdout or "").splitlines():
                    low = line.strip().lower()
                    if low.startswith("level:"):
                        battery_pct = int(low.split(":", 1)[1].strip())
                    elif low.startswith("temperature:"):
                        temp_c = round(int(low.split(":", 1)[1].strip()) / 10.0, 1)
            except Exception:
                pass
        return {
            "adb_state": state,
            "usb_connected": state == "device",
            "stream_connected": self._connected,
            "mirror_fps": self.mirror_fps(),
            "battery_pct": battery_pct,
            "temp_c": temp_c,
            "foreground_package": self.foreground_package() if state == "device" else "",
            "last_error": self._last_error,
        }

    def disconnect(self) -> None:
        self._stop_event.set()
        self._connected = False
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None
        if self._server_proc is not None:
            try:
                self._server_proc.terminate()
            except Exception:
                pass
            self._server_proc = None
        if self.adb_cmd:
            try:
                self._adb_run("forward", "--remove", f"tcp:{self._port}", timeout=2.0)
            except Exception:
                pass
