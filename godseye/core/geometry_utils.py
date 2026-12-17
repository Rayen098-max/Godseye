"""Shared pure CV/geometry helpers for Godseye bots (no bot dependencies)."""
from typing import List, Tuple
import cv2
import numpy as np


def point_in_poly(pt: Tuple[float, float], norm_poly: List[List[float]], w: int, h: int) -> bool:
    if not norm_poly or w <= 0 or h <= 0:
        return False
    poly = np.array([[int(px * w), int(py * h)] for px, py in norm_poly], np.int32)
    return cv2.pointPolygonTest(poly, pt, False) >= 0


def rect_distance(rect1: Tuple[float, float, float, float], rect2: Tuple[float, float, float, float]) -> float:
    x1, y1, x1b, y1b = rect1
    x2, y2, x2b, y2b = rect2
    left = x2b < x1
    right = x1b < x2
    bottom = y2b < y1
    top = y1b < y2
    if top and left:
        return float(np.hypot(x1 - x2b, y1b - y2))
    if left and bottom:
        return float(np.hypot(x1 - x2b, y1 - y2b))
    if bottom and right:
        return float(np.hypot(x1b - x2, y1 - y2b))
    if right and top:
        return float(np.hypot(x1b - x2, y1b - y2))
    if left:
        return float(x1 - x2b)
    if right:
        return float(x2 - x1b)
    if bottom:
        return float(y1 - y2b)
    if top:
        return float(y2 - y1b)
    return 0.0


def extract_torso_hist(frame_bgr: np.ndarray, box_xyxy: List[float]) -> np.ndarray:
    h_img, w_img = frame_bgr.shape[:2]
    x1 = max(0, min(w_img, int(box_xyxy[0])))
    y1 = max(0, min(h_img, int(box_xyxy[1])))
    x2 = max(0, min(w_img, int(box_xyxy[2])))
    y2 = max(0, min(h_img, int(box_xyxy[3])))
    h_box = y2 - y1
    if h_box <= 2 or x2 <= x1:
        return np.zeros((256,), dtype=np.float32)
    crop = frame_bgr[y1 + int(h_box * 0.20) : y1 + int(h_box * 0.58), x1:x2]
    if crop.size == 0:
        return np.zeros((256,), dtype=np.float32)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist.flatten()


def hist_similarity(h1: np.ndarray, h2: np.ndarray) -> float:
    if h1 is None or h2 is None or h1.size == 0 or h2.size == 0:
        return 0.0
    return float(cv2.compareHist(h1.astype(np.float32), h2.astype(np.float32), cv2.HISTCMP_CORREL))


def crop_box_padded(frame_bgr: np.ndarray, box_xyxy: List[float], pad: int = 50) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    x1 = max(0, int(box_xyxy[0]) - pad)
    y1 = max(0, int(box_xyxy[1]) - pad)
    x2 = min(w, int(box_xyxy[2]) + pad)
    y2 = min(h, int(box_xyxy[3]) + pad)
    if x2 <= x1 or y2 <= y1:
        return frame_bgr
    return frame_bgr[y1:y2, x1:x2]
