"""
iVMS-4200 4-Camera Screen Capture & Motion Gate:
- Automatically locates and focuses the iVMS-4200 window on Windows.
- Slices the 2x2 grid into 4 camera feeds: Camera_08, Camera_09, Camera_10, Camera_11.
- Applies a fast Motion Gate so idle quadrants skip AI/CV inference.
"""
import time
import logging
from typing import Dict
import numpy as np
import cv2
import mss

logger = logging.getLogger("iVMSCapture")


class iVMSScreenCapture:
    CAMERA_NAMES = ["Camera_08", "Camera_09", "Camera_10", "Camera_11"]

    def __init__(self, window_keyword: str = "iVMS-4200", motion_threshold: float = 0.012):
        self.window_keyword = window_keyword
        self.motion_threshold = motion_threshold
        self.sct = mss.mss()
        self.prev_gray: Dict[str, np.ndarray] = {}

    def focus_ivms_window(self) -> Dict[str, int]:
        """Navigates to and activates the iVMS-4200 window; falls back to primary monitor."""
        try:
            import pygetwindow as gw
            windows = [w for w in gw.getWindowsWithTitle(self.window_keyword) if w.width > 200 and w.height > 200]
            if windows:
                win = windows[0]
                if win.isMinimized:
                    win.restore()
                try:
                    win.activate()
                    time.sleep(0.35)
                except Exception:
                    pass
                return {
                    "left": max(0, win.left),
                    "top": max(0, win.top),
                    "width": win.width,
                    "height": win.height,
                }
        except Exception as e:
            logger.debug(f"Window lookup fallback: {e}")

        monitor = self.sct.monitors[1]
        return {
            "left": monitor["left"],
            "top": monitor["top"],
            "width": monitor["width"],
            "height": monitor["height"],
        }

    def grab_full_and_quadrants(self):
        """Captures the 2x2 grid, returning (full_bgr, {CamName: BGR_Frame})."""
        region = self.focus_ivms_window()
        raw = np.array(self.sct.grab(region))
        bgr = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)

        h, w = bgr.shape[:2]
        mid_y, mid_x = h // 2, w // 2
        quads = {
            self.CAMERA_NAMES[0]: bgr[0:mid_y, 0:mid_x],
            self.CAMERA_NAMES[1]: bgr[0:mid_y, mid_x:w],
            self.CAMERA_NAMES[2]: bgr[mid_y:h, 0:mid_x],
            self.CAMERA_NAMES[3]: bgr[mid_y:h, mid_x:w],
        }
        return bgr, quads

    def grab_quadrants(self) -> Dict[str, np.ndarray]:
        _, quads = self.grab_full_and_quadrants()
        return quads

    def has_motion(self, cam_name: str, frame_bgr: np.ndarray) -> bool:
        small = cv2.resize(frame_bgr, (160, 90))
        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)

        prev = self.prev_gray.get(cam_name)
        self.prev_gray[cam_name] = gray
        if prev is None:
            return True

        diff = cv2.absdiff(prev, gray)
        changed_ratio = np.count_nonzero(diff > 20) / diff.size
        return changed_ratio >= self.motion_threshold
