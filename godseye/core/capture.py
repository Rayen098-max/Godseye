"""
iVMS-4200 Capture Wrapper:
- Wraps ivms_capture.iVMSScreenCapture without breaking existing scripts
- Extracts 4 quadrants, computes frame hashes, motion energy, occlusion checks,
  OpenD3D 24586 flat-grey/OCR detection, and saves JPEG evidence crops only.
"""
import ctypes
import hashlib
import os
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple
import cv2
import numpy as np

from ivms_capture import iVMSScreenCapture
from godseye.core.clock import ocr_text_region


def compute_frame_hash(img_bgr: np.ndarray) -> str:
    small = cv2.resize(img_bgr, (160, 90))
    return hashlib.sha256(small.tobytes()).hexdigest()[:16]


def save_evidence_crop(
    img_bgr: np.ndarray,
    crops_root: str,
    date_str: str,
    bot_name: str,
    camera: str,
    ts_tag: str,
    quality: int = 85,
) -> Tuple[str, str]:
    """Saves a small JPEG evidence crop and returns (crop_path, frame_hash). Never writes video."""
    out_dir = os.path.join(crops_root, date_str, bot_name)
    os.makedirs(out_dir, exist_ok=True)
    fhash = compute_frame_hash(img_bgr)
    safe_ts = ts_tag.replace(":", "-").replace(" ", "_")
    fname = f"{camera}_{safe_ts}_{fhash}.jpg"
    fpath = os.path.join(out_dir, fname)
    cv2.imwrite(fpath, img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return fpath, fhash


def check_ivms_foreground(window_keyword: str = "iVMS-4200") -> Tuple[bool, str]:
    """Checks via Win32 API whether iVMS-4200 is the active foreground window."""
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
    """Reliably restores and foregrounds the main iVMS-4200 window on Windows."""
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
            SW_RESTORE = 9
            if user32.IsIconic(hwnd):
                user32.ShowWindow(hwnd, SW_RESTORE)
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
        return {
            "left": max(0, win.left),
            "top": max(0, win.top),
            "width": win.width,
            "height": win.height,
        }
    except Exception:
        return None


def detect_opend3d_quadrant(
    quad_bgr: np.ndarray,
    ocr_fn: Optional[Callable[[np.ndarray], Tuple[str, float]]] = None,
) -> Tuple[bool, str]:
    """Detects OpenD3D ErrMsgErrorCode24586 via flat-grey signature + optional OCR."""
    gray = cv2.cvtColor(quad_bgr, cv2.COLOR_BGR2GRAY)
    std = float(np.std(gray))
    mean = float(np.mean(gray))
    # Flat grey error panel typically has very low variance across most of the quadrant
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


@dataclass
class CaptureFrame:
    wall_ts: float
    full_bgr: np.ndarray
    grid_hash: str
    quads: Dict[str, np.ndarray]
    quad_hashes: Dict[str, str]
    motion_ratios: Dict[str, float]
    foreground_ok: bool
    foreground_detail: str
    window_rect: Dict[str, int]


class CaptureManager:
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
        self._prev_gray: Dict[str, np.ndarray] = {}

    def focus_and_rect(self) -> Dict[str, int]:
        rect = bring_ivms_to_front(self.window_keyword)
        if rect:
            return rect
        return self.raw_capture.focus_ivms_window()

    def _slice_grid(self, full_bgr: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        h, w = full_bgr.shape[:2]
        x1 = max(0, int(self.grid_crop_norm[0] * w))
        y1 = max(0, int(self.grid_crop_norm[1] * h))
        x2 = min(w, int(self.grid_crop_norm[2] * w))
        y2 = min(h, int(self.grid_crop_norm[3] * h))
        grid = full_bgr[y1:y2, x1:x2]
        gh, gw = grid.shape[:2]
        mid_y, mid_x = gh // 2, gw // 2
        quads = {
            self.CAMERAS[0]: grid[0:mid_y, 0:mid_x],
            self.CAMERAS[1]: grid[0:mid_y, mid_x:gw],
            self.CAMERAS[2]: grid[mid_y:gh, 0:mid_x],
            self.CAMERAS[3]: grid[mid_y:gh, mid_x:gw],
        }
        return grid, quads

    def _motion_ratio(self, cam: str, frame_bgr: np.ndarray) -> float:
        small = cv2.resize(frame_bgr, (160, 90))
        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        prev = self._prev_gray.get(cam)
        self._prev_gray[cam] = gray
        if prev is None:
            return 1.0
        diff = cv2.absdiff(prev, gray)
        return float(np.count_nonzero(diff > 20) / diff.size)

    def grab(self) -> CaptureFrame:
        wall_ts = time.time()
        rect = self.focus_and_rect() if self.check_foreground else {"left": 0, "top": 0, "width": 1920, "height": 1080}
        fg_ok, fg_detail = check_ivms_foreground(self.window_keyword) if self.check_foreground else (True, "ok")

        raw = np.array(self.raw_capture.sct.grab(rect))
        full_bgr = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
        grid_bgr, quads = self._slice_grid(full_bgr)
        grid_hash = compute_frame_hash(grid_bgr)
        quad_hashes = {cam: compute_frame_hash(q) for cam, q in quads.items()}
        motion_ratios = {cam: self._motion_ratio(cam, q) for cam, q in quads.items()}

        return CaptureFrame(
            wall_ts=wall_ts,
            full_bgr=full_bgr,
            grid_hash=grid_hash,
            quads=quads,
            quad_hashes=quad_hashes,
            motion_ratios=motion_ratios,
            foreground_ok=fg_ok,
            foreground_detail=fg_detail,
            window_rect=rect,
        )

    def frame_from_grid_image(self, grid_bgr: np.ndarray, wall_ts: Optional[float] = None) -> CaptureFrame:
        """Builds a CaptureFrame from an in-memory 2x2 grid image (useful for benchmarks & tests)."""
        wall_ts = wall_ts or time.time()
        _, quads = self._slice_grid(grid_bgr)
        return CaptureFrame(
            wall_ts=wall_ts,
            full_bgr=grid_bgr,
            grid_hash=compute_frame_hash(grid_bgr),
            quads=quads,
            quad_hashes={cam: compute_frame_hash(q) for cam, q in quads.items()},
            motion_ratios={cam: self._motion_ratio(cam, q) for cam, q in quads.items()},
            foreground_ok=True,
            foreground_detail="synthetic-or-file",
            window_rect={"left": 0, "top": 0, "width": grid_bgr.shape[1], "height": grid_bgr.shape[0]},
        )
