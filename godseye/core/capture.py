"""
Unified Capture Contract & Backend Router:
`CaptureManager.grab()` returns a `CaptureFrame` consumed by all downstream bots.
Delegates to either `TabletCaptureBackend` (v4 USB scrcpy mirror, default)
or `WindowCaptureBackend` (legacy iVMS-4200 desktop capture fallback).
"""
import hashlib
import os
import time
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple
import cv2
import numpy as np

from godseye.core.capture_tablet import TabletCaptureBackend
from godseye.core.capture_window import (
    WindowCaptureBackend,
    bring_ivms_to_front,
    check_ivms_foreground,
    detect_opend3d_quadrant,
)


def compute_frame_hash(img_bgr: np.ndarray) -> str:
    small = cv2.resize(img_bgr, (160, 90))
    return hashlib.sha256(small.tobytes()).hexdigest()[:16]


def save_evidence_crop(
    img_bgr: np.ndarray,
    crops_root: str,
    date_str: str,
    bot_name: str,
    camera_key: str,
    ts_tag: str,
    quality: int = 85,
) -> Tuple[str, str]:
    """Saves a small JPEG evidence crop and returns (crop_path, frame_hash). Never writes video."""
    out_dir = os.path.join(crops_root, date_str, bot_name)
    os.makedirs(out_dir, exist_ok=True)
    fhash = compute_frame_hash(img_bgr)
    safe_ts = ts_tag.replace(":", "-").replace(" ", "_")
    fname = f"{camera_key}_{safe_ts}_{fhash}.jpg"
    fpath = os.path.join(out_dir, fname)
    cv2.imwrite(fpath, img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return fpath, fhash


@dataclass
class CaptureFrame:
    wall_ts: float
    full_bgr: np.ndarray
    grid_hash: str
    layout: str = "12up"
    tiles: Dict[str, np.ndarray] = field(default_factory=dict)
    tile_hashes: Dict[str, str] = field(default_factory=dict)
    tile_rects: Dict[str, Tuple[int, int, int, int]] = field(default_factory=dict)
    video_rects: Dict[str, Tuple[int, int, int, int]] = field(default_factory=dict)
    motion_ratios: Dict[str, float] = field(default_factory=dict)
    link_ok: bool = True
    link_detail: str = "ok"
    mirror_fps: float = 0.0
    window_rect: Dict[str, int] = field(default_factory=dict)

    # Backwards-compatible aliases preserved for the CaptureFrame seam
    @property
    def quads(self) -> Dict[str, np.ndarray]:
        return self.tiles

    @property
    def quad_hashes(self) -> Dict[str, str]:
        return self.tile_hashes

    @property
    def foreground_ok(self) -> bool:
        return self.link_ok

    @property
    def foreground_detail(self) -> str:
        return self.link_detail


class CaptureManager:
    def __init__(
        self,
        backend: str = "tablet",
        layout: str = "12up",
        tablet_link=None,
        grid_crop_norm: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
        motion_threshold: float = 0.012,
        check_foreground: bool = True,
        window_keyword: str = "iVMS-4200",
    ):
        self.backend_name = backend
        self.layout = layout
        self.motion_threshold = motion_threshold
        self._prev_gray: Dict[str, np.ndarray] = {}

        if backend == "window":
            self.backend = WindowCaptureBackend(
                window_keyword=window_keyword,
                grid_crop_norm=grid_crop_norm,
                motion_threshold=motion_threshold,
                check_foreground=check_foreground,
            )
            self.layout = "4up"
        else:
            self.backend = TabletCaptureBackend(
                tablet_link=tablet_link,
                layout=layout,
                grid_roi_norm=grid_crop_norm,
            )

    def set_layout(self, layout: str) -> None:
        self.layout = layout
        if isinstance(self.backend, TabletCaptureBackend):
            self.backend.set_layout(layout)

    def _motion_ratio(self, key: str, frame_bgr: np.ndarray) -> float:
        small = cv2.resize(frame_bgr, (160, 90))
        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        prev = self._prev_gray.get(key)
        self._prev_gray[key] = gray
        if prev is None:
            return 1.0
        diff = cv2.absdiff(prev, gray)
        return float(np.count_nonzero(diff > 20) / diff.size)

    def grab(self) -> Optional[CaptureFrame]:
        if isinstance(self.backend, WindowCaptureBackend):
            full_bgr, wall_ts, fg_ok, fg_detail, rect = self.backend.grab_raw()
            grid_bgr, tiles, trects, vrects = self.backend.slice_tiles(full_bgr)
            lay = "4up"
            mirror_fps = 0.0
        else:
            full_bgr, wall_ts, fg_ok, fg_detail, mirror_fps = self.backend.grab_raw()
            if full_bgr is None:
                return None
            grid_bgr, tiles, trects, vrects = self.backend.slice_tiles(full_bgr, layout=self.layout)
            rect = {"left": 0, "top": 0, "width": full_bgr.shape[1], "height": full_bgr.shape[0]}
            lay = self.layout

        grid_hash = compute_frame_hash(grid_bgr)
        tile_hashes = {k: compute_frame_hash(t) for k, t in tiles.items()}
        motion_ratios = {k: self._motion_ratio(k, t) for k, t in tiles.items()}

        return CaptureFrame(
            wall_ts=wall_ts,
            full_bgr=full_bgr,
            grid_hash=grid_hash,
            layout=lay,
            tiles=tiles,
            tile_hashes=tile_hashes,
            tile_rects=trects,
            video_rects=vrects,
            motion_ratios=motion_ratios,
            link_ok=fg_ok,
            link_detail=fg_detail,
            mirror_fps=mirror_fps,
            window_rect=rect,
        )

    def frame_from_grid_image(
        self,
        grid_bgr: np.ndarray,
        wall_ts: Optional[float] = None,
        layout: Optional[str] = None,
    ) -> CaptureFrame:
        wall_ts = wall_ts if wall_ts is not None else time.time()
        lay = layout or self.layout
        if isinstance(self.backend, WindowCaptureBackend):
            _, tiles, trects, vrects = self.backend.slice_tiles(grid_bgr)
            lay = "4up"
        else:
            _, tiles, trects, vrects = self.backend.slice_tiles(grid_bgr, layout=lay)

        return CaptureFrame(
            wall_ts=wall_ts,
            full_bgr=grid_bgr,
            grid_hash=compute_frame_hash(grid_bgr),
            layout=lay,
            tiles=tiles,
            tile_hashes={k: compute_frame_hash(t) for k, t in tiles.items()},
            tile_rects=trects,
            video_rects=vrects,
            motion_ratios={k: self._motion_ratio(k, t) for k, t in tiles.items()},
            link_ok=True,
            link_detail="synthetic-or-file",
            mirror_fps=15.0,
            window_rect={"left": 0, "top": 0, "width": grid_bgr.shape[1], "height": grid_bgr.shape[0]},
        )
