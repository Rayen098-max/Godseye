"""
Legacy Desktop Window Capture Backend (iVMS-4200 via Win32 + mss).
Kept as a fallback backend behind CaptureManager.
"""
import ctypes
import time
from typing import Callable, Dict, Optional, Tuple
import cv2
import numpy as np

from ivms_capture import iVMSScreenCapture
from godseye.core.clock import ocr_text_region
from godseye.core.tilerect import find_video_rect


def check_ivms_foreground(window_keyword: str = "iVMS-4200") -> Tuple[bool, str]:
    try:
        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return False, "No active foreground window"
        length = user32.GetWindowTextLengthW(hwnd)
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value or ""
        if window_keyword.lower() in title.lower():
            return True, title
        return False, f"Foreground window is '{title}'"
    except Exception as e:
        return True, f"Win32 check unavailable ({e})"


def bring_ivms_to_front(window_keyword: str = "iVMS-4200", min_w: int = 600, min_h: int = 400) -> Optional[Dict[str, int]]:
    try:
        import pygetwindow as gw
        wins = [w for w in gw.getWindowsWithTitle(window_keyword) if w.width >= min_w and w.height >= min_h]
        if not wins:
            return None
        win = max(wins, key=lambda w: w.width * w.height)
        hwnd = getattr(win, "_hWnd", None)
        if hwnd:
            user32 = ctypes.windll.user32
            kernel32 = ctypes.windll.kernel32
            if user32.IsIconic(hwnd):
                user32.ShowWindow(hwnd, 9)
            fg_hwnd = user32.GetForegroundWindow()
            cur_tid = kernel32.GetCurrentThreadId()
            fg_tid = user32.GetWindowThreadProcessId(fg_hwnd, None) if fg_hwnd else 0
            target_tid = user32.GetWindowThreadProcessId(hwnd, None)
            if fg_tid and fg_tid != cur_tid:
                user32.AttachThreadInput(cur_tid, fg_tid, True)
            if target_tid and target_tid != cur_tid:
                user32.AttachThreadInput(cur_tid, target_tid, True)
            user32.BringWindowToTop(hwnd)
            user32.SetForegroundWindow(hwnd)
            if fg_tid and fg_tid != cur_tid:
                user32.AttachThreadInput(cur_tid, fg_tid, False)
            if target_tid and target_tid != cur_tid:
                user32.AttachThreadInput(cur_tid, target_tid, False)
            time.sleep(0.6)
        else:
            if win.isMinimized:
                win.restore()
            win.activate()
            time.sleep(0.6)
        return {"left": max(0, win.left), "top": max(0, win.top), "width": win.width, "height": win.height}
    except Exception:
        return None


def detect_opend3d_quadrant(
    quad_bgr: np.ndarray,
    ocr_fn: Optional[Callable[[np.ndarray], Tuple[str, float]]] = None,
) -> Tuple[bool, str]:
    gray = cv2.cvtColor(quad_bgr, cv2.COLOR_BGR2GRAY)
    std = float(np.std(gray))
    mean = float(np.mean(gray))
    is_flat_grey = std < 14.0 and 30.0 <= mean <= 165.0
    if not is_flat_grey:
        return False, ""
    text, _ = ocr_text_region(quad_bgr, (0.05, 0.25, 0.95, 0.75), ocr_fn=ocr_fn)
    lower = text.lower()
    if any(tok in lower for tok in ("opend3d", "24586", "playback failed", "errmsg")):
        return True, text.strip()
    if std < 5.0:
        return True, f"Flat grey frame (std={std:.2f}, mean={mean:.1f})"
    return False, ""


class WindowCaptureBackend:
    CAMERAS = list(iVMSScreenCapture.CAMERA_NAMES)

    def __init__(
        self,
        window_keyword: str = "iVMS-4200",
        grid_crop_norm: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
        motion_threshold: float = 0.012,
        check_foreground: bool = True,
    ):
        self.window_keyword = window_keyword
        self.grid_crop_norm = grid_crop_norm
        self.motion_threshold = motion_threshold
        self.check_foreground = check_foreground
        self.raw_capture = iVMSScreenCapture(window_keyword=window_keyword, motion_threshold=motion_threshold)

    def focus_and_rect(self) -> Dict[str, int]:
        rect = bring_ivms_to_front(self.window_keyword)
        if rect:
            return rect
        return self.raw_capture.focus_ivms_window()

    def grab_raw(self) -> Tuple[np.ndarray, float, bool, str, Dict[str, int]]:
        wall_ts = time.time()
        rect = self.focus_and_rect() if self.check_foreground else {"left": 0, "top": 0, "width": 1920, "height": 1080}
        fg_ok, fg_detail = check_ivms_foreground(self.window_keyword) if self.check_foreground else (True, "ok")
        raw = np.array(self.raw_capture.sct.grab(rect))
        full_bgr = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
        return full_bgr, wall_ts, fg_ok, fg_detail, rect

    def slice_tiles(self, full_bgr: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray], Dict[str, Tuple[int, int, int, int]], Dict[str, Tuple[int, int, int, int]]]:
        h, w = full_bgr.shape[:2]
        x1 = max(0, int(self.grid_crop_norm[0] * w))
        y1 = max(0, int(self.grid_crop_norm[1] * h))
        x2 = min(w, int(self.grid_crop_norm[2] * w))
        y2 = min(h, int(self.grid_crop_norm[3] * h))
        grid = full_bgr[y1:y2, x1:x2]
        gh, gw = grid.shape[:2]
        mid_y, mid_x = gh // 2, gw // 2
        rects = {
            self.CAMERAS[0]: (0, 0, mid_x, mid_y),
            self.CAMERAS[1]: (mid_x, 0, gw - mid_x, mid_y),
            self.CAMERAS[2]: (0, mid_y, mid_x, gh - mid_y),
            self.CAMERAS[3]: (mid_x, mid_y, gw - mid_x, gh - mid_y),
        }
        tiles = {}
        vrects = {}
        for k, (tx, ty, tw, th) in rects.items():
            t = grid[ty : ty + th, tx : tx + tw]
            tiles[k] = t
            vrects[k] = find_video_rect(t)
        return grid, tiles, rects, vrects
