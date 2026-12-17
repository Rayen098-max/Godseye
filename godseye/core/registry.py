"""
Camera-Keyed Zone Registry (v4):
  godseye/registry/stores/<store_key>/cameras/<camera_key>.json
  godseye/registry/stores/<store_key>/cameras/<camera_key>.jpg

Zones are normalised 0..1 inside the camera's own video rectangle (never tile pixels).
Tiles resolve by visual appearance (pHash + ORB) across ALL stores, then confirm on OSD label.
"""
import base64
import glob
import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

from godseye.core.tilerect import find_video_rect, norm_poly_to_tile_px

DEFAULT_REGISTRY_ROOT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "registry"
)

CANONICAL_ZONE_NAMES: List[str] = [
    "Sleep Lab",
    "Mattress Zone",
    "Mattress Recommender T",
    "Foot Massager",
    "Chair and Desk",
    "Recliner Bed",
    "Recliner Sofa",
    "Billing",
    "Accessories",
    "Touchscreen TV",
    "Door",
    "ignore",
]


def canonicalize_zone_name(raw_name: str) -> str:
    norm = " ".join(raw_name.replace("_", " ").strip().lower().split())
    mapping = {z.lower(): z for z in CANONICAL_ZONE_NAMES}
    mapping.update({
        "door entrance": "Door",
        "chair desk": "Chair and Desk",
        "chair & desk": "Chair and Desk",
        "chair": "Chair and Desk",
        "adjustable desk": "Chair and Desk",
        "billing counter": "Billing",
        "massage recliner": "Recliner Sofa",
        "bedding": "Mattress Zone",
        "mattress": "Mattress Zone",
        "mattress rec t": "Mattress Recommender T",
        "mattress recommender": "Mattress Recommender T",
    })
    return mapping.get(norm, raw_name.strip())


def compute_phash(img_bgr: np.ndarray) -> str:
    """64-bit DCT perceptual hash as 16-char hex string."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(small)[:8, :8]
    med = float(np.median(dct[1:, 1:])) if dct.size > 1 else 0.0
    bits = (dct.flatten() > med).astype(np.uint8)
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return f"{val:016x}"


def phash_similarity(h1: str, h2: str) -> float:
    if not h1 or not h2 or len(h1) != len(h2):
        return 0.0
    try:
        x = int(h1, 16) ^ int(h2, 16)
        dist = x.bit_count()
        return max(0.0, 1.0 - (dist / (len(h1) * 4.0)))
    except ValueError:
        return 0.0


def compute_orb_b64(img_bgr: np.ndarray, max_features: int = 128) -> str:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (320, 180), interpolation=cv2.INTER_AREA)
    orb = cv2.ORB_create(nfeatures=max_features)
    _, des = orb.detectAndCompute(gray, None)
    if des is None or len(des) == 0:
        return ""
    # Store shape + raw uint8 bytes compressed in base64
    arr = des[:max_features].astype(np.uint8)
    header = np.array([arr.shape[0], arr.shape[1]], dtype=np.uint16).tobytes()
    return base64.b64encode(header + arr.tobytes()).decode("ascii")


def _decode_orb(b64_str: str) -> Optional[np.ndarray]:
    if not b64_str:
        return None
    try:
        raw = base64.b64decode(b64_str.encode("ascii"))
        rows, cols = np.frombuffer(raw[:4], dtype=np.uint16)
        arr = np.frombuffer(raw[4:], dtype=np.uint8).reshape((int(rows), int(cols)))
        return arr
    except Exception:
        return None


def orb_similarity(des1: Optional[np.ndarray], des2: Optional[np.ndarray]) -> float:
    if des1 is None or des2 is None or len(des1) < 4 or len(des2) < 4:
        return 0.0
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des1, des2)
    if not matches:
        return 0.0
    good = [m for m in matches if m.distance <= 52]
    denom = max(1, min(len(des1), len(des2)))
    return min(1.0, len(good) / float(denom))


@dataclass
class TileMatch:
    status: str  # "mapped" | "camera_unmapped" | "stale_calibration"
    store_key: str
    camera_key: str
    version: int
    confidence: float
    appearance_score: float
    label_agreed: Optional[bool]
    video_rect: Tuple[int, int, int, int]
    rescaled_zones: List[Dict[str, Any]] = field(default_factory=list)
    entry: Optional[Dict[str, Any]] = None
    reason: str = ""


class CameraRegistry:
    def __init__(self, root_dir: str = DEFAULT_REGISTRY_ROOT):
        self.root_dir = root_dir
        self._entries: List[Dict[str, Any]] = []
        self._orb_cache: Dict[Tuple[str, str], Optional[np.ndarray]] = {}
        self.reload()

    def _cam_dir(self, store_key: str) -> str:
        return os.path.join(self.root_dir, "stores", store_key, "cameras")

    def reload(self) -> List[Dict[str, Any]]:
        self._entries = []
        self._orb_cache = {}
        pattern = os.path.join(self.root_dir, "stores", "*", "cameras", "*.json")
        for path in sorted(glob.glob(pattern)):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self._entries.append(data)
            orb_b64 = data.get("fingerprint", {}).get("orb", "")
            self._orb_cache[(data["store_key"], data["camera_key"])] = _decode_orb(orb_b64)
        return self._entries

    def list_entries(self, store_key: Optional[str] = None) -> List[Dict[str, Any]]:
        if store_key is None:
            return list(self._entries)
        return [e for e in self._entries if e.get("store_key") == store_key]

    def get_entry(self, store_key: str, camera_key: str) -> Optional[Dict[str, Any]]:
        for e in self._entries:
            if e.get("store_key") == store_key and e.get("camera_key") == camera_key:
                return e
        return None

    def save_camera(
        self,
        store_key: str,
        camera_key: str,
        snapshot_bgr: np.ndarray,
        zones: List[Dict[str, Any]],
        label_osd: str = "",
        video_rect: Optional[Tuple[int, int, int, int]] = None,
    ) -> Dict[str, Any]:
        cdir = self._cam_dir(store_key)
        os.makedirs(cdir, exist_ok=True)
        json_path = os.path.join(cdir, f"{camera_key}.json")
        jpg_path = os.path.join(cdir, f"{camera_key}.jpg")

        vx, vy, vw, vh = video_rect or find_video_rect(snapshot_bgr)
        video_crop = snapshot_bgr[vy : vy + vh, vx : vx + vw] if (vw > 0 and vh > 0) else snapshot_bgr
        cv2.imwrite(jpg_path, video_crop, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

        prev_ver = 0
        if os.path.exists(json_path):
            with open(json_path, "r", encoding="utf-8") as f:
                prev_ver = int(json.load(f).get("version", 0))

        clean_zones = []
        for z in zones:
            zname = canonicalize_zone_name(str(z["name"]))
            ztype = z.get("type") or ("door" if zname.lower() == "door" else ("ignore" if zname.lower() == "ignore" else "sop"))
            poly = [[round(float(px), 4), round(float(py), 4)] for px, py in z["polygon"]]
            clean_zones.append({"name": zname, "type": ztype, "polygon": poly})

        rel_snap = f"registry/stores/{store_key}/cameras/{camera_key}.jpg"
        entry = {
            "store_key": store_key,
            "camera_key": camera_key,
            "label_osd": label_osd.strip(),
            "aspect": round(float(vw) / max(1.0, float(vh)), 2),
            "version": prev_ver + 1,
            "marked_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
            "snapshot": rel_snap,
            "fingerprint": {
                "phash": compute_phash(video_crop),
                "orb": compute_orb_b64(video_crop),
            },
            "zones": clean_zones,
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(entry, f, indent=2)
        self.reload()
        return entry

    def rescale_zones(self, entry: Dict[str, Any], video_rect: Tuple[int, int, int, int]) -> List[Dict[str, Any]]:
        out = []
        for z in entry.get("zones", []):
            pts = norm_poly_to_tile_px(z["polygon"], video_rect).tolist()
            out.append({
                "name": z["name"],
                "type": z["type"],
                "polygon_norm": z["polygon"],
                "polygon_px": pts,
            })
        return out

    def resolve_tile(
        self,
        tile_bgr: np.ndarray,
        video_rect: Optional[Tuple[int, int, int, int]] = None,
        ocr_label: str = "",
        match_threshold: float = 0.58,
        drift_threshold: float = 0.42,
        min_margin: float = 0.06,
    ) -> TileMatch:
        vrect = video_rect or find_video_rect(tile_bgr)
        vx, vy, vw, vh = vrect
        crop = tile_bgr[vy : vy + vh, vx : vx + vw] if (vw > 0 and vh > 0) else tile_bgr

        if not self._entries:
            return TileMatch("camera_unmapped", "unmapped", "unmapped", 0, 0.0, 0.0, None, vrect, reason="registry_empty")

        tile_phash = compute_phash(crop)
        tile_orb = _decode_orb(compute_orb_b64(crop))

        scored: List[Tuple[float, Dict[str, Any]]] = []
        for entry in self._entries:
            fp = entry.get("fingerprint", {})
            psim = phash_similarity(tile_phash, fp.get("phash", ""))
            ref_orb = self._orb_cache.get((entry["store_key"], entry["camera_key"]))
            osim = orb_similarity(tile_orb, ref_orb)
            # Blend perceptual hash and local ORB keypoints (falls back to phash if featureless)
            if tile_orb is not None and ref_orb is not None:
                app_score = 0.55 * psim + 0.45 * osim
            else:
                app_score = psim
            scored.append((app_score, entry))

        scored.sort(key=lambda x: x[0], reverse=True)
        best_score, best_entry = scored[0]
        second_score = scored[1][0] if len(scored) > 1 else 0.0
        margin = best_score - second_score

        # Never match by label_osd alone; appearance must pass threshold and margin
        if best_score < drift_threshold:
            return TileMatch(
                "camera_unmapped", "unmapped", "unmapped", 0, round(best_score, 3), round(best_score, 3), None, vrect,
                reason=f"below_drift_threshold({best_score:.2f})",
            )

        if best_score < match_threshold:
            return TileMatch(
                "stale_calibration",
                best_entry["store_key"],
                best_entry["camera_key"],
                int(best_entry.get("version", 1)),
                round(best_score, 3),
                round(best_score, 3),
                None,
                vrect,
                reason=f"drift_detected({best_score:.2f}<{match_threshold})",
            )

        if len(scored) > 1 and margin < min_margin:
            return TileMatch(
                "camera_unmapped", "unmapped", "unmapped", 0, round(best_score, 3), round(best_score, 3), None, vrect,
                reason=f"ambiguous_margin({margin:.3f}<{min_margin})",
            )

        # Confirm on OSD label (never used alone; raises/downgrades confidence)
        label_agreed: Optional[bool] = None
        conf = best_score
        expected_lbl = str(best_entry.get("label_osd") or "").strip().lower()
        got_lbl = str(ocr_label or "").strip().lower()
        if expected_lbl and got_lbl:
            if expected_lbl in got_lbl or got_lbl in expected_lbl:
                label_agreed = True
                conf = min(1.0, conf + 0.12)
            else:
                label_agreed = False
                conf = max(0.0, conf - 0.18)

        return TileMatch(
            status="mapped",
            store_key=best_entry["store_key"],
            camera_key=best_entry["camera_key"],
            version=int(best_entry.get("version", 1)),
            confidence=round(conf, 3),
            appearance_score=round(best_score, 3),
            label_agreed=label_agreed,
            video_rect=vrect,
            rescaled_zones=self.rescale_zones(best_entry, vrect),
            entry=best_entry,
        )

    def store_progress(self, store_key: str, expected_camera_keys: Optional[List[str]] = None) -> Dict[str, Any]:
        entries = self.list_entries(store_key)
        marked = sorted(e["camera_key"] for e in entries)
        if expected_camera_keys:
            pending = [k for k in expected_camera_keys if k not in marked]
        else:
            pending = []
        return {"store_key": store_key, "marked": marked, "pending": pending, "marked_count": len(marked)}
