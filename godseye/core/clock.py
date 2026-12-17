"""
OSD Timestamp Parsing, Per-Camera Clock Offsets, Content-Time Normalisation,
and Measured Playback Speed Calculation.
"""
import os
import re
import shutil
import statistics
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Callable, Deque, Dict, Optional, Tuple
import cv2
import numpy as np


# Matches DD-MM-YYYY ... HH:MM:SS (e.g., "16-12-2026 Wed 11:00:08") or YYYY-MM-DD HH:MM:SS
_RE_DMY = re.compile(r"(\d{2})[-/](\d{2})[-/](\d{4}).*?(\d{2}):(\d{2}):(\d{2})")
_RE_YMD = re.compile(r"(\d{4})[-/](\d{2})[-/](\d{2}).*?(\d{2}):(\d{2}):(\d{2})")


def find_tesseract_cmd() -> Optional[str]:
    env_cmd = os.getenv("TESSERACT_CMD", "").strip()
    local_app = os.environ.get("LOCALAPPDATA", "")
    candidates = [
        env_cmd,
        os.path.join(local_app, "Programs", "Tesseract-OCR", "tesseract.exe") if local_app else "",
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        shutil.which("tesseract") or "",
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return None


@dataclass
class OSDRead:
    ts_osd: Optional[datetime]
    raw_text: str
    confidence: float
    trust: str  # "high" | "low"


def parse_timestamp_text(text: str) -> Optional[datetime]:
    cleaned = text.replace("\n", " ").strip()
    m = _RE_DMY.search(cleaned)
    if m:
        day, mon, yr, hh, mm, ss = (int(x) for x in m.groups())
        try:
            return datetime(yr, mon, day, hh, mm, ss)
        except ValueError:
            pass
    m = _RE_YMD.search(cleaned)
    if m:
        yr, mon, day, hh, mm, ss = (int(x) for x in m.groups())
        try:
            return datetime(yr, mon, day, hh, mm, ss)
        except ValueError:
            pass
    return None


def preprocess_osd_crop(crop_bgr: np.ndarray, otsu: bool = False) -> np.ndarray:
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    up = cv2.resize(gray, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
    if otsu:
        _, thresh = cv2.threshold(up, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        # White OSD text with dark outline -> threshold bright pixels and invert for Tesseract
        _, thresh = cv2.threshold(up, 180, 255, cv2.THRESH_BINARY)
    inv = cv2.bitwise_not(thresh)
    # Tesseract performs much better with generous white padding around the text
    return cv2.copyMakeBorder(inv, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)


def default_ocr_fn(crop_bgr: np.ndarray) -> Tuple[str, float]:
    import pytesseract

    cmd = find_tesseract_cmd()
    if not cmd:
        raise FileNotFoundError("tesseract.exe not found; install Tesseract-OCR or set TESSERACT_CMD.")
    pytesseract.pytesseract.tesseract_cmd = cmd
    cfg = "--psm 6"
    for use_otsu in (False, True):
        proc = preprocess_osd_crop(crop_bgr, otsu=use_otsu)
        data = pytesseract.image_to_data(proc, config=cfg, output_type=pytesseract.Output.DICT)
        words = [w for w in data.get("text", []) if w and w.strip()]
        confs = [float(c) for c, w in zip(data.get("conf", []), data.get("text", [])) if w and w.strip() and float(c) >= 0]
        text = " ".join(words)
        conf = (sum(confs) / len(confs) / 100.0) if confs else 0.0
        if parse_timestamp_text(text) is not None or use_otsu:
            return text, conf
    return "", 0.0


def ocr_text_region(
    img_bgr: np.ndarray,
    roi_norm: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    ocr_fn: Optional[Callable[[np.ndarray], Tuple[str, float]]] = None,
) -> Tuple[str, float]:
    h, w = img_bgr.shape[:2]
    x1 = max(0, int(roi_norm[0] * w))
    y1 = max(0, int(roi_norm[1] * h))
    x2 = min(w, int(roi_norm[2] * w))
    y2 = min(h, int(roi_norm[3] * h))
    crop = img_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return "", 0.0
    fn = ocr_fn or default_ocr_fn
    try:
        return fn(crop)
    except Exception:
        return "", 0.0


def read_tile_osd_label(
    tile_bgr: np.ndarray,
    label_roi_norm: Tuple[float, float, float, float] = (0.55, 0.84, 0.99, 0.99),
    ocr_fn: Optional[Callable[[np.ndarray], Tuple[str, float]]] = None,
) -> Tuple[str, float]:
    """Reads the burned-in camera label (e.g. 'Camera 09') from a tile."""
    text, conf = ocr_text_region(tile_bgr, label_roi_norm, ocr_fn=ocr_fn)
    cleaned = " ".join(text.strip().split())
    if cleaned:
        return cleaned, conf
    # Fallback: top-left overlay bar
    text2, conf2 = ocr_text_region(tile_bgr, (0.0, 0.0, 0.45, 0.12), ocr_fn=ocr_fn)
    return " ".join(text2.strip().split()), conf2


class ClockNormalizer:
    """
    Normalizes per-camera burned-in OSD clocks to a shared reference timeline,
    falls back to chunk-relative time (trust=low) on unreadable OCR,
    and measures real playback speed from >= 20 content/wall samples.
    """

    def __init__(
        self,
        reference_camera: str = "Camera_08",
        osd_roi_norm: Tuple[float, float, float, float] = (0.0, 0.0, 0.58, 0.15),
        min_speed_samples: int = 20,
        ocr_fn: Optional[Callable[[np.ndarray], Tuple[str, float]]] = None,
    ):
        self.reference_camera = reference_camera
        self.osd_roi_norm = osd_roi_norm
        self.min_speed_samples = min_speed_samples
        self.ocr_fn = ocr_fn

        self._offset_samples: Dict[str, Deque[float]] = {}
        self._cam_offsets_sec: Dict[str, float] = {reference_camera: 0.0}
        self._last_ref_osd: Optional[datetime] = None
        self._last_cam_ts: Dict[str, datetime] = {}
        self._last_cam_wall: Dict[str, float] = {}
        self._speed_samples: Deque[Tuple[float, float]] = deque(maxlen=max(60, min_speed_samples * 2))
        self._chunk_start_content: Optional[datetime] = None
        self._chunk_start_wall: Optional[float] = None

    def set_reference_camera(self, ref_key: str) -> None:
        self.reference_camera = ref_key
        self._cam_offsets_sec.setdefault(ref_key, 0.0)

    def set_chunk_anchor(self, content_ts: datetime, wall_ts: float) -> None:
        self._chunk_start_content = content_ts
        self._chunk_start_wall = wall_ts

    def read_osd(self, quad_bgr: np.ndarray) -> OSDRead:
        text, conf = ocr_text_region(quad_bgr, self.osd_roi_norm, ocr_fn=self.ocr_fn)
        ts = parse_timestamp_text(text)
        trust = "high" if (ts is not None and conf >= 0.45) else "low"
        return OSDRead(ts_osd=ts, raw_text=text, confidence=conf, trust=trust)

    def normalize(
        self,
        camera: str,
        quad_bgr: np.ndarray,
        wall_ts: float,
        speed_hint: float = 1.0,
    ) -> Dict[str, object]:
        osd = self.read_osd(quad_bgr)

        if osd.ts_osd is not None:
            if camera == self.reference_camera:
                self._last_ref_osd = osd.ts_osd
                self._speed_samples.append((wall_ts, osd.ts_osd.timestamp()))
                if self._chunk_start_content is None:
                    self.set_chunk_anchor(osd.ts_osd, wall_ts)
            elif self._last_ref_osd is not None:
                diff = (osd.ts_osd - self._last_ref_osd).total_seconds()
                if abs(diff) <= 120.0:  # plausible camera clock skew (seconds, not live jump)
                    buf = self._offset_samples.setdefault(camera, deque(maxlen=30))
                    buf.append(diff)
                    self._cam_offsets_sec[camera] = float(statistics.median(buf))

            offset = self._cam_offsets_sec.get(camera, 0.0)
            norm_dt = osd.ts_osd - timedelta(seconds=offset)
            self._last_cam_ts[camera] = norm_dt
            self._last_cam_wall[camera] = wall_ts
            return {
                "ts_content": norm_dt.isoformat(timespec="seconds"),
                "ts_osd_raw": osd.ts_osd.isoformat(timespec="seconds"),
                "raw_text": osd.raw_text,
                "offset_sec": round(offset, 2),
                "confidence": round(osd.confidence, 3),
                "trust": osd.trust,
                "ocr_ok": True,
            }

        # Fallback: chunk-relative time with trust="low"
        if camera in self._last_cam_ts and camera in self._last_cam_wall:
            dt_wall = max(0.0, wall_ts - self._last_cam_wall[camera])
            est = self._last_cam_ts[camera] + timedelta(seconds=dt_wall * max(0.1, speed_hint))
        elif self._chunk_start_content is not None and self._chunk_start_wall is not None:
            dt_wall = max(0.0, wall_ts - self._chunk_start_wall)
            est = self._chunk_start_content + timedelta(seconds=dt_wall * max(0.1, speed_hint))
        else:
            est = datetime.fromtimestamp(wall_ts)

        return {
            "ts_content": est.isoformat(timespec="seconds"),
            "ts_osd_raw": "",
            "raw_text": osd.raw_text,
            "offset_sec": round(self._cam_offsets_sec.get(camera, 0.0), 2),
            "confidence": round(osd.confidence, 3),
            "trust": "low",
            "ocr_ok": False,
        }

    def measured_speed(self) -> Optional[float]:
        """Returns smoothed content_sec / wall_sec over >= min_speed_samples, or None if insufficient."""
        if len(self._speed_samples) < self.min_speed_samples:
            return None
        w0, c0 = self._speed_samples[0]
        w1, c1 = self._speed_samples[-1]
        dw = w1 - w0
        if dw <= 0.5:
            return None
        return round(max(0.0, (c1 - c0) / dw), 3)

    def reset_speed_window(self) -> None:
        self._speed_samples.clear()

    @staticmethod
    def looks_like_live_fallback(ts_osd: Optional[datetime], now_dt: Optional[datetime] = None, tolerance_sec: float = 120.0) -> bool:
        if ts_osd is None:
            return False
        now_dt = now_dt or datetime.now()
        return abs((now_dt - ts_osd).total_seconds()) <= tolerance_sec
