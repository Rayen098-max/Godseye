"""
True Video Rectangle Detector inside a Tile (Letterbox / Pillarbox Trimming).
Zones are normalized 0..1 inside the camera's true video rectangle, NEVER the raw cell,
so a camera's map survives moving across 12up, 4up, 1up, mirror widths, and aspect ratios.
"""
from typing import List, Tuple
import cv2
import numpy as np


def find_video_rect(
    tile_bgr: np.ndarray,
    black_luma_max: float = 28.0,
    var_min: float = 6.0,
) -> Tuple[int, int, int, int]:
    """
    Finds the true content video rectangle (vx, vy, vw, vh) inside a tile by trimming
    uniform black/grey letterbox (top/bottom) and pillarbox (left/right) bars.
    """
    if tile_bgr is None or tile_bgr.size == 0:
        return (0, 0, 0, 0)
    h, w = tile_bgr.shape[:2]
    if h < 16 or w < 16:
        return (0, 0, w, h)

    gray = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2GRAY)
    row_std = np.std(gray, axis=1)
    row_mean = np.mean(gray, axis=1)
    col_std = np.std(gray, axis=0)
    col_mean = np.mean(gray, axis=0)

    def _is_bar(std_val: float, mean_val: float) -> bool:
        return (std_val < var_min and mean_val <= black_luma_max) or std_val < 1.5

    top = 0
    while top < h - 16 and _is_bar(float(row_std[top]), float(row_mean[top])):
        top += 1

    bottom = h - 1
    while bottom > top + 16 and _is_bar(float(row_std[bottom]), float(row_mean[bottom])):
        bottom -= 1

    left = 0
    while left < w - 16 and _is_bar(float(col_std[left]), float(col_mean[left])):
        left += 1

    right = w - 1
    while right > left + 16 and _is_bar(float(col_std[right]), float(col_mean[right])):
        right -= 1

    vw = right - left + 1
    vh = bottom - top + 1
    if vw < 16 or vh < 16:
        return (0, 0, w, h)
    return (int(left), int(top), int(vw), int(vh))


def norm_poly_to_tile_px(
    poly_norm: List[List[float]],
    video_rect: Tuple[int, int, int, int],
) -> np.ndarray:
    vx, vy, vw, vh = video_rect
    return np.array(
        [[int(round(vx + px * vw)), int(round(vy + py * vh))] for px, py in poly_norm],
        dtype=np.int32,
    )


def tile_px_to_norm_pt(
    pt_xy: Tuple[float, float],
    video_rect: Tuple[int, int, int, int],
) -> Tuple[float, float]:
    vx, vy, vw, vh = video_rect
    if vw <= 0 or vh <= 0:
        return (0.0, 0.0)
    return ((float(pt_xy[0]) - vx) / float(vw), (float(pt_xy[1]) - vy) / float(vh))


def point_in_video_zone(
    pt_xy: Tuple[float, float],
    poly_norm: List[List[float]],
    video_rect: Tuple[int, int, int, int],
) -> bool:
    if not poly_norm or video_rect[2] <= 0 or video_rect[3] <= 0:
        return False
    pts = norm_poly_to_tile_px(poly_norm, video_rect)
    return cv2.pointPolygonTest(pts, (float(pt_xy[0]), float(pt_xy[1])), False) >= 0
