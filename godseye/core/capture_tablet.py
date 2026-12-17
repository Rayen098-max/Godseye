"""
USB Tablet Mirror Capture Backend:
Decodes mirrored frames from TabletLink, crops optional app chrome,
slices into 12up (3x4), 4up (2x2), or 1up (1x1) tiles, and finds each tile's
letterbox/pillarbox-trimmed video rectangle via tilerect.
"""
import time
from typing import Dict, Optional, Tuple
import numpy as np

from godseye.core.tilerect import find_video_rect

LAYOUT_GRIDS: Dict[str, Tuple[int, int]] = {
    "12up": (3, 4),  # 3 cols x 4 rows -> ~640x272 per cell at 1920 width
    "4up": (2, 2),
    "1up": (1, 1),
}


class TabletCaptureBackend:
    def __init__(
        self,
        tablet_link=None,
        layout: str = "12up",
        grid_roi_norm: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
        max_width: int = 1920,
    ):
        self.tablet_link = tablet_link
        self.layout = layout if layout in LAYOUT_GRIDS else "12up"
        self.grid_roi_norm = grid_roi_norm
        self.max_width = max_width

    def ensure_link(self):
        if self.tablet_link is None:
            from godseye.core.tablet_link import TabletLink
            self.tablet_link = TabletLink(max_width=self.max_width)
        return self.tablet_link

    def set_layout(self, layout: str) -> None:
        if layout in LAYOUT_GRIDS:
            self.layout = layout

    def grab_raw(self) -> Tuple[Optional[np.ndarray], float, bool, str, float]:
        link = self.ensure_link()
        res = link.latest_frame()
        if res is None:
            # Try connecting once if not yet started
            if not link.is_alive():
                link.connect()
                time.sleep(0.4)
                res = link.latest_frame()
        if res is None:
            return None, time.time(), False, link._last_error or "No frame from tablet mirror", 0.0
        bgr, wall_ts = res
        return bgr, wall_ts, link.is_alive() or True, "ok", link.mirror_fps()

    def slice_tiles(
        self,
        full_bgr: np.ndarray,
        layout: Optional[str] = None,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray], Dict[str, Tuple[int, int, int, int]], Dict[str, Tuple[int, int, int, int]]]:
        lay = layout if (layout in LAYOUT_GRIDS) else self.layout
        cols, rows = LAYOUT_GRIDS[lay]

        h, w = full_bgr.shape[:2]
        gx1 = max(0, int(self.grid_roi_norm[0] * w))
        gy1 = max(0, int(self.grid_roi_norm[1] * h))
        gx2 = min(w, int(self.grid_roi_norm[2] * w))
        gy2 = min(h, int(self.grid_roi_norm[3] * h))
        grid = full_bgr[gy1:gy2, gx1:gx2]
        gh, gw = grid.shape[:2]

        cell_w = gw // cols
        cell_h = gh // rows

        tiles: Dict[str, np.ndarray] = {}
        tile_rects: Dict[str, Tuple[int, int, int, int]] = {}
        video_rects: Dict[str, Tuple[int, int, int, int]] = {}

        idx = 0
        for r in range(rows):
            for c in range(cols):
                tx = c * cell_w
                ty = r * cell_h
                tw = (gw - tx) if c == cols - 1 else cell_w
                th = (gh - ty) if r == rows - 1 else cell_h
                tkey = f"tile_{idx:02d}"
                tile_bgr = grid[ty : ty + th, tx : tx + tw]
                tiles[tkey] = tile_bgr
                tile_rects[tkey] = (gx1 + tx, gy1 + ty, tw, th)
                video_rects[tkey] = find_video_rect(tile_bgr)
                idx += 1

        return grid, tiles, tile_rects, video_rects
