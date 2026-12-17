"""
GODSEYE: Door-Triggered, Crowd-Analysis Showcase 4-Camera Retail Auditing Pipeline
- Color-Coded Live Showcase HUD (ON by default, press 'q' or Ctrl+C to quit):
  * BLUE Boxes   : Pre-marked Store Objects/Zones (Bedding, Chair & Desk, Massage Recliner, Sleep Lab)
  * YELLOW Boxes : CRE / Salespersons (matched via CRE_SUIT in geometry_sheet.xlsx)
  * GREEN Boxes  : Individual Customers (CUST-xxx | GRP-xxx) + live walk trails
  * RED Boxes    : Door Trigger Zones (wake/sleep trigger)
  * Interaction Lines : Drawn between Customer (Green) <-> CRE (Yellow) & Object (Blue)
- Outputs Crowd-Analysis charts on exit: Movement Tracks, Stationary Heatmap, Timeline Graph
  alongside the 3-tab Excel Audit Workbook (godseye_audit_report.xlsx).
"""
import os
import csv
import time
import queue
import signal
import argparse
import threading
import logging
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any
import numpy as np
import cv2
from dotenv import load_dotenv
from ultralytics import YOLO

from ivms_capture import iVMSScreenCapture
from geometry_sheet import GeometrySheetManager
from calibrate_zones import DEFAULT_ZONES
from hybrid_auditor import HybridAuditor
from audit_workbook import AuditWorkbook
from crowd_visualizer import rect_distance, generate_tracks_and_heatmap, generate_timeline_graph

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("GodseyePipeline")

PLAYBACK_SPEED = float(os.getenv("PLAYBACK_SPEED", "8.0"))
STORE_OPEN_HOUR = 11
STORE_CLOSE_HOUR = 21
CRITICAL_8PT_ZONES = {"Sleep_Lab", "Mattress_Zone", "Mattress_Recommender_T", "Foot_Massager"}
PROCESSED_DIR = "processed_data"

# Crowd-Analysis Showcase BGR Colors
COLOR_OBJECT_BLUE = (255, 100, 0)
COLOR_CRE_YELLOW = (0, 255, 255)
COLOR_CUST_GREEN = (0, 255, 0)
COLOR_DOOR_RED = (0, 0, 255)
COLOR_LINK_CYAN = (255, 255, 0)


def extract_appearance_hist(frame_bgr: np.ndarray, box_xyxy: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = [max(0, int(v)) for v in box_xyxy]
    h_box = y2 - y1
    crop = frame_bgr[y1 + int(h_box * 0.2) : y1 + int(h_box * 0.6), x1:x2]
    if crop.size == 0:
        return np.zeros((256,), dtype=np.float32)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist.flatten()


def is_cre_staff(frame_bgr: np.ndarray, box_xyxy: np.ndarray, cre_suits: List[Dict[str, Any]]) -> Optional[str]:
    """
    Identifies CRE / Salespersons by:
    1. Custom CRE_SUIT HSV histograms calibrated in geometry_sheet.xlsx.
    2. Built-in Blue Coat (H: 92-135, S: 35-195, V: 60-215) OR Dark Blue T-Shirt (V: 18-115).
    """
    hist = extract_appearance_hist(frame_bgr, box_xyxy)
    if cre_suits:
        for suit in cre_suits:
            sim = float(cv2.compareHist(hist.astype(np.float32), suit["hist"].astype(np.float32), cv2.HISTCMP_CORREL))
            if sim >= 0.70:
                return suit["name"]

    x1, y1, x2, y2 = [max(0, int(v)) for v in box_xyxy]
    h_box = y2 - y1
    torso = frame_bgr[y1 + int(h_box * 0.20) : y1 + int(h_box * 0.58), x1:x2]
    if torso.size == 0:
        return None
    hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    blue_coat = (h_ch >= 92) & (h_ch <= 135) & (s_ch >= 35) & (s_ch <= 195) & (v_ch >= 60) & (v_ch <= 215)
    dark_blue_tshirt = (h_ch >= 92) & (h_ch <= 138) & (s_ch >= 35) & (v_ch >= 18) & (v_ch <= 115)

    if float(np.mean(blue_coat)) >= 0.28:
        return "CRE_Blue_Coat"
    if float(np.mean(dark_blue_tshirt)) >= 0.28:
        return "CRE_Dark_Blue_Tee"
    return None


def point_in_poly(pt: Tuple[float, float], norm_poly: List[List[float]], w: int, h: int) -> bool:
    poly = np.array([[int(px * w), int(py * h)] for px, py in norm_poly], np.int32)
    return cv2.pointPolygonTest(poly, pt, False) >= 0


class CustomerBot(threading.Thread):
    """Dedicated per-customer worker bot tracking individual ID, trail, and Tab 2 scoring."""

    def __init__(
        self,
        customer_id: str,
        group_id: str,
        appearance_vec: np.ndarray,
        day_type: str,
        auditor: HybridAuditor,
        workbook: AuditWorkbook,
        wb_lock: threading.Lock,
    ):
        super().__init__(daemon=True)
        self.customer_id = customer_id
        self.group_id = group_id
        self.appearance_vec = appearance_vec
        self.day_type = day_type
        self.auditor = auditor
        self.workbook = workbook
        self.wb_lock = wb_lock

        self.entry_real_time = time.time()
        self.last_seen_real_time = time.time()
        self.zone_dwell_start: Dict[str, float] = {}
        self.zone_audited: set = set()
        self.rough_observations: List[str] = []
        self.global_trail: List[Tuple[int, int]] = []  # Stitched 2x2 coordinates for Crowd-Analysis heatmap/tracks
        self.has_entered_floor = False
        self.active = True
        self.task_queue: queue.Queue = queue.Queue()

    def store_duration_minutes(self) -> float:
        return ((self.last_seen_real_time - self.entry_real_time) * PLAYBACK_SPEED) / 60.0

    def enqueue_zone_crop(self, cam_name: str, zone_name: str, crop_bgr: np.ndarray):
        self.task_queue.put(("CROP", cam_name, zone_name, crop_bgr))

    def log_event(self, cam_name: str, zone_name: str, message: str, source_tier: str = "CV-Local"):
        self.rough_observations.append(f"[{zone_name}] {message}")
        with self.wb_lock:
            self.workbook.log_rough_observation(
                cam_name, self.group_id, self.customer_id, zone_name, message, source_tier, day_type=self.day_type
            )

    def stop_and_score(self, reason: str = "Exited Door"):
        if not self.active:
            return
        self.active = False
        self.task_queue.put(("STOP", reason, None, None))

    def run(self):
        while True:
            item = self.task_queue.get()
            kind = item[0]
            if kind == "STOP":
                reason = item[1]
                self.log_event("Cam1_Entrance", "Door_Entrance", f"{self.customer_id} session closed ({reason}).")
                duration_mins = self.store_duration_minutes()
                eval_res = self.auditor.score_customer_journey(
                    self.customer_id, self.group_id, self.day_type, duration_mins, self.rough_observations
                )
                with self.wb_lock:
                    self.workbook.log_parameter_scorecard(
                        self.customer_id, self.group_id, self.day_type, duration_mins, eval_res
                    )
                logger.info(f"[{self.customer_id}] Bot scored Tab 2 ({duration_mins:.2f} store mins).")
                break

            elif kind == "CROP":
                _, cam_name, zone_name, crop_bgr = item
                ai_res = self.auditor.analyze_zone_crop(
                    crop_bgr, zone_name, self.customer_id, is_critical_8pt=(zone_name in CRITICAL_8PT_ZONES)
                )
                obs_text = ai_res.get("observation", f"{self.customer_id} interacted at {zone_name}.")
                self.log_event(cam_name, zone_name, obs_text, ai_res.get("source_tier", "Ollama-Local"))


class GodseyePipeline:
    CAMERAS = iVMSScreenCapture.CAMERA_NAMES  # ["Camera_08", "Camera_09", "Camera_10", "Camera_11"]
    QUAD_OFFSETS = {
        "Camera_08": (0, 0),
        "Camera_09": (1, 0),
        "Camera_10": (0, 1),
        "Camera_11": (1, 1),
    }

    def __init__(
        self,
        store_name: str = "Andheri_Lux",
        video_source: Optional[str] = None,
        ignore_hours: bool = False,
        show_hud: bool = True,
    ):
        self.running = True
        self.store_name = store_name
        self.video_source = video_source
        self.ignore_hours = ignore_hours
        self.show_hud = show_hud

        os.makedirs(PROCESSED_DIR, exist_ok=True)
        self.movement_csv = open(os.path.join(PROCESSED_DIR, "movement_data.csv"), "w", newline="", encoding="utf-8")
        self.movement_writer = csv.writer(self.movement_csv)
        self.movement_writer.writerow(["Customer_ID", "Entry_Time", "Exit_Time", "Coordinates_Flat"])

        self.crowd_csv = open(os.path.join(PROCESSED_DIR, "crowd_data.csv"), "w", newline="", encoding="utf-8")
        self.crowd_writer = csv.writer(self.crowd_csv)
        self.crowd_writer.writerow(["Timestamp", "Customer_Count", "CRE_Count", "Active_Interactions", "Peak_Occupancy"])
        self.saved_ref_grid = False

        self.auditor = HybridAuditor()
        self.workbook = AuditWorkbook()
        self.wb_lock = threading.Lock()
        self.capture = iVMSScreenCapture() if not video_source else None
        self.cap = cv2.VideoCapture(video_source) if video_source else None

        geo_mgr = GeometrySheetManager()
        try:
            geo = geo_mgr.load_store_geometry(store_name)
        except ValueError:
            logger.warning(f"Store '{store_name}' not calibrated in geometry_sheet.xlsx. Using default fallback zones.")
            geo = {"doors": {}, "zones": DEFAULT_ZONES, "cre_suits": []}

        self.doors_cfg = geo["doors"] or {"Camera_11": {"Door_Entrance": [[0.10, 0.05], [0.35, 0.05], [0.35, 0.25], [0.10, 0.25]]}}
        self.zones_cfg = geo["zones"] or {}
        self.cre_suits = geo["cre_suits"]

        self.model = YOLO("yolov8n_openvino_model") if os.path.exists("yolov8n_openvino_model") else YOLO("yolov8n.pt")

        self.local_to_global: Dict[Tuple[str, int], str] = {}
        self.bots: Dict[str, CustomerBot] = {}
        self.exited_cache: Dict[str, CustomerBot] = {}
        self.cust_counter = 0
        self.group_counter = 0
        self.last_door_entry_time = 0.0
        self.current_group_id = "GRP-001"
        self.quad_size = (640, 360)  # Standard showcase cell size -> 1280x720 stitched HUD

    def _within_operating_hours(self) -> bool:
        if self.ignore_hours:
            return True
        hr = datetime.now().hour
        return STORE_OPEN_HOUR <= hr < STORE_CLOSE_HOUR

    def _active_bots(self) -> List[CustomerBot]:
        return [b for b in self.bots.values() if b.active]

    def _spawn_or_match_bot(self, cam_name: str, local_id: int, hist: np.ndarray, in_door: bool, day_type: str) -> Optional[str]:
        key = (cam_name, local_id)
        if key in self.local_to_global:
            return self.local_to_global[key]

        best_id, best_sim = None, 0.0
        for cid, bot in self.bots.items():
            if bot.active:
                sim = float(cv2.compareHist(hist.astype(np.float32), bot.appearance_vec.astype(np.float32), cv2.HISTCMP_CORREL))
                if sim > best_sim:
                    best_sim, best_id = sim, cid
        if best_sim >= 0.78 and best_id:
            self.local_to_global[key] = best_id
            return best_id

        if not in_door:
            return None

        now = time.time()
        for cid, old_bot in list(self.exited_cache.items()):
            if now - old_bot.last_seen_real_time <= 1800:
                sim = float(cv2.compareHist(hist.astype(np.float32), old_bot.appearance_vec.astype(np.float32), cv2.HISTCMP_CORREL))
                if sim >= 0.84:
                    del self.exited_cache[cid]
                    new_bot = CustomerBot(cid, old_bot.group_id, hist, day_type, self.auditor, self.workbook, self.wb_lock)
                    new_bot.start()
                    new_bot.log_event(cam_name, "Door_Entrance", f"{cid} re-entered through door (30-min Re-Entry Cache).", "ReID-Cache")
                    self.bots[cid] = new_bot
                    self.local_to_global[key] = cid
                    return cid

        self.cust_counter += 1
        cid = f"CUST-{self.cust_counter:03d}"
        if now - self.last_door_entry_time > 4.0 or self.group_counter == 0:
            self.group_counter += 1
            self.current_group_id = f"GRP-{self.group_counter:03d}"
        self.last_door_entry_time = now

        bot = CustomerBot(cid, self.current_group_id, hist, day_type, self.auditor, self.workbook, self.wb_lock)
        bot.start()
        bot.log_event(cam_name, "Door_Entrance", f"{cid} ({self.current_group_id}) walked through door on {cam_name}.")
        self.bots[cid] = bot
        self.local_to_global[key] = cid
        logger.info(f"DOOR TRIGGER -> Spawned {cid} ({self.current_group_id})")
        return cid

    def _archive_bot(self, bot: CustomerBot, reason: str):
        bot.stop_and_score(reason)
        flat = [coord for pt in bot.global_trail for coord in pt]
        self.movement_writer.writerow([
            bot.customer_id,
            datetime.fromtimestamp(bot.entry_real_time).isoformat(),
            datetime.now().isoformat(),
            *flat
        ])
        self.movement_csv.flush()
        self.exited_cache[bot.customer_id] = bot

    def _draw_static_geometry(self, vis: np.ndarray, cam_name: str):
        """Draws RED Door zones & BLUE predefined Store Object boxes."""
        h, w = vis.shape[:2]
        for dname, poly in self.doors_cfg.get(cam_name, {}).items():
            pts = np.array([[int(px * w), int(py * h)] for px, py in poly], np.int32)
            cv2.polylines(vis, [pts], True, COLOR_DOOR_RED, 2)
            cv2.putText(vis, f"DOOR:{dname}", (pts[0][0], max(15, pts[0][1] - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_DOOR_RED, 2)

        for zname, poly in self.zones_cfg.get(cam_name, {}).items():
            pts = np.array([[int(px * w), int(py * h)] for px, py in poly], np.int32)
            cv2.polylines(vis, [pts], True, COLOR_OBJECT_BLUE, 2)
            cv2.putText(vis, zname, (pts[0][0] + 4, pts[0][1] + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_OBJECT_BLUE, 2)

    def process_quadrant(self, cam_name: str, frame: np.ndarray, day_type: str, run_yolo: bool) -> Tuple[np.ndarray, int, int, int]:
        vis = cv2.resize(frame, self.quad_size)
        self._draw_static_geometry(vis, cam_name)

        if not run_yolo:
            cv2.putText(vis, f"{cam_name} [SLEEPING]", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)
            return vis, 0, 0, 0

        h, w = frame.shape[:2]
        sx_scale = self.quad_size[0] / w
        sy_scale = self.quad_size[1] / h
        ox_idx, oy_idx = self.QUAD_OFFSETS[cam_name]
        ox_px, oy_px = ox_idx * self.quad_size[0], oy_idx * self.quad_size[1]

        results = self.model.track(frame, persist=True, classes=[0], tracker="bytetrack.yaml", verbose=False)
        if not results or results[0].boxes is None or results[0].boxes.id is None:
            cv2.putText(vis, f"{cam_name} [ACTIVE]", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_CUST_GREEN, 2)
            return vis, 0, 0, 0

        boxes = results[0].boxes.xyxy.cpu().numpy()
        track_ids = results[0].boxes.id.int().cpu().numpy()

        cre_items = []
        cust_items = []
        door_polys = self.doors_cfg.get(cam_name, {})

        for box, tid in zip(boxes, track_ids):
            cx, cy = (box[0] + box[2]) / 2.0, box[3]
            cre_name = is_cre_staff(frame, box, self.cre_suits)
            if cre_name:
                cre_items.append((cre_name, box, (cx, cy)))
                continue

            in_door = any(point_in_poly((cx, cy), poly, w, h) for poly in door_polys.values())
            hist = extract_appearance_hist(frame, box)
            cid = self._spawn_or_match_bot(cam_name, int(tid), hist, in_door, day_type)
            if cid:
                cust_items.append((cid, box, (cx, cy), in_door))

        now = time.time()
        cam_zones = self.zones_cfg.get(cam_name, {})
        interactions_here = 0

        # Draw YELLOW boxes for CRE Staff
        for cre_name, cbox, _ in cre_items:
            x1, y1, x2, y2 = int(cbox[0] * sx_scale), int(cbox[1] * sy_scale), int(cbox[2] * sx_scale), int(cbox[3] * sy_scale)
            cv2.rectangle(vis, (x1, y1), (x2, y2), COLOR_CRE_YELLOW, 2)
            cv2.putText(vis, f"CRE:{cre_name}", (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_CRE_YELLOW, 2)

        # Process & Draw GREEN boxes for Customers
        for cid, box, (cx, cy), in_door in cust_items:
            bot = self.bots[cid]
            if not bot.active:
                continue
            bot.last_seen_real_time = now

            vx1, vy1, vx2, vy2 = int(box[0] * sx_scale), int(box[1] * sy_scale), int(box[2] * sx_scale), int(box[3] * sy_scale)
            vcx, vcy = (vx1 + vx2) // 2, vy2
            bot.global_trail.append((ox_px + vcx, oy_px + vcy))

            cv2.rectangle(vis, (vx1, vy1), (vx2, vy2), COLOR_CUST_GREEN, 2)
            cv2.putText(vis, f"{cid}|{bot.group_id}", (vx1, max(15, vy1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_CUST_GREEN, 2)

            # Draw recent customer walk trail on quadrant
            local_pts = [(pt[0] - ox_px, pt[1] - oy_px) for pt in bot.global_trail[-25:] if ox_px <= pt[0] < ox_px + self.quad_size[0]]
            for i in range(len(local_pts) - 1):
                cv2.line(vis, local_pts[i], local_pts[i + 1], COLOR_CUST_GREEN, 2)

            if not in_door:
                bot.has_entered_floor = True
            elif in_door and bot.has_entered_floor and (now - bot.entry_real_time) > 5.0:
                self._archive_bot(bot, "Walked out through Door")
                continue

            # CRE <-> Customer interaction line (Crowd-Analysis rect_distance)
            for cre_name, cbox, _ in cre_items:
                dist = rect_distance(tuple(box), tuple(cbox))
                if dist < w * 0.10:
                    interactions_here += 1
                    ccx, ccy = int(((cbox[0] + cbox[2]) / 2) * sx_scale), int(((cbox[1] + cbox[3]) / 2) * sy_scale)
                    cv2.line(vis, ((vx1 + vx2) // 2, (vy1 + vy2) // 2), (ccx, ccy), COLOR_LINK_CYAN, 2)
                    obs_key = f"CRE_NEAR_{cam_name}"
                    if obs_key not in bot.zone_audited:
                        bot.zone_audited.add(obs_key)
                        bot.log_event(cam_name, "Floor", f"{cre_name} approached and engaged {cid}.", "CV-Proximity")

            # Object / Zone dwell check
            for zname, poly in cam_zones.items():
                if point_in_poly((cx, cy), poly, w, h):
                    interactions_here += 1
                    if zname not in bot.zone_dwell_start:
                        bot.zone_dwell_start[zname] = now
                    dwell_sec = (now - bot.zone_dwell_start[zname]) * PLAYBACK_SPEED
                    cv2.putText(vis, f"{zname}:{dwell_sec:.0f}s", (vx1, min(self.quad_size[1] - 5, vy2 + 15)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_OBJECT_BLUE, 2)

                    if (now - bot.zone_dwell_start[zname]) >= 2.0 and zname not in bot.zone_audited:
                        bot.zone_audited.add(zname)
                        x1, y1, x2, y2 = [max(0, int(v)) for v in box]
                        pad = 60
                        crop = frame[max(0, y1 - pad) : min(h, y2 + pad), max(0, x1 - pad) : min(w, x2 + pad)]
                        bot.enqueue_zone_crop(cam_name, zname, crop)

        cv2.putText(vis, f"{cam_name} | Cust:{len(cust_items)} CRE:{len(cre_items)}", (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_CUST_GREEN, 2)
        return vis, len(cust_items), len(cre_items), interactions_here

    def run(self):
        signal.signal(signal.SIGINT, lambda s, f: setattr(self, "running", False))
        logger.info(f"GODSEYE Showcase Ready | Store: {self.store_name} | Hours: {STORE_OPEN_HOUR:02d}:00-{STORE_CLOSE_HOUR:02d}:00")

        try:
            while self.running:
                if not self._within_operating_hours():
                    if datetime.now().hour >= STORE_CLOSE_HOUR:
                        logger.info("Past 21:00 closing time. Finalizing open sessions...")
                        break
                    time.sleep(15)
                    continue

                day_type = "Weekend" if datetime.now().weekday() >= 5 else "Weekday"
                active_count = len(self._active_bots())
                target_cams = None if active_count > 0 else set(self.doors_cfg.keys())

                if self.capture:
                    quads = self.capture.grab_quadrants()
                else:
                    ret, frame = self.cap.read()
                    if not ret:
                        break
                    h, w = frame.shape[:2]
                    quads = {
                        self.CAMERAS[0]: frame[0 : h // 2, 0 : w // 2],
                        self.CAMERAS[1]: frame[0 : h // 2, w // 2 : w],
                        self.CAMERAS[2]: frame[h // 2 : h, 0 : w // 2],
                        self.CAMERAS[3]: frame[h // 2 : h, w // 2 : w],
                    }

                if not self.saved_ref_grid:
                    ref_top = np.hstack([cv2.resize(quads[self.CAMERAS[0]], self.quad_size), cv2.resize(quads[self.CAMERAS[1]], self.quad_size)])
                    ref_bot = np.hstack([cv2.resize(quads[self.CAMERAS[2]], self.quad_size), cv2.resize(quads[self.CAMERAS[3]], self.quad_size)])
                    cv2.imwrite(os.path.join(PROCESSED_DIR, "reference_grid.jpg"), np.vstack([ref_top, ref_bot]))
                    self.saved_ref_grid = True

                vis_quads = {}
                tot_cust, tot_cre, tot_inter = 0, 0, 0
                for cam_name, qf in quads.items():
                    should_run = target_cams is None or cam_name in target_cams
                    if should_run and self.capture and not self.capture.has_motion(cam_name, qf):
                        should_run = active_count > 0  # Keep active overlays if customers inside
                    v_img, nc, ncre, nint = self.process_quadrant(cam_name, qf, day_type, should_run)
                    vis_quads[cam_name] = v_img
                    tot_cust += nc
                    tot_cre += ncre
                    tot_inter += nint

                # Log Crowd-Analysis time-series row
                self.crowd_writer.writerow([datetime.now().isoformat(), active_count or tot_cust, tot_cre, tot_inter, int(active_count >= 3)])
                self.crowd_csv.flush()

                # Render Live 2x2 Showcase HUD Window
                if self.show_hud:
                    top_row = np.hstack([vis_quads[self.CAMERAS[0]], vis_quads[self.CAMERAS[1]]])
                    bot_row = np.hstack([vis_quads[self.CAMERAS[2]], vis_quads[self.CAMERAS[3]]])
                    hud = np.vstack([top_row, bot_row])
                    mode_txt = "ACTIVE MONITORING" if active_count > 0 else "IDLE DOOR WATCH (SLEEPING)"
                    banner = f"GODSEYE [{self.store_name}] | {mode_txt} | Active Cust:{active_count} | BLUE=Object YELLOW=CRE GREEN=Customer | 'q'=Quit"
                    cv2.rectangle(hud, (0, 0), (hud.shape[1], 30), (20, 20, 20), -1)
                    cv2.putText(hud, banner, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
                    cv2.imshow("GODSEYE Live Showcase (Crowd-Analysis Mode)", hud)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                now = time.time()
                for bot in self._active_bots():
                    if (now - bot.last_seen_real_time) > 30.0:
                        self._archive_bot(bot, "Session Timeout")

                time.sleep(0.03)
        finally:
            for bot in self._active_bots():
                self._archive_bot(bot, "Pipeline Shutdown")
            for bot in self.bots.values():
                bot.join(timeout=5.0)
            self.movement_csv.close()
            self.crowd_csv.close()
            if self.cap:
                self.cap.release()
            if self.show_hud:
                cv2.destroyAllWindows()

            # Generate Crowd-Analysis Movement Tracks, Stationary Heatmap & Timeline Graph
            generate_tracks_and_heatmap(show_windows=False)
            generate_timeline_graph()
            logger.info(
                f"Session Complete | Local Ollama: {self.auditor.local_calls_used} | "
                f"Secondary Local: {self.auditor.secondary_calls_used} | Charts saved in processed_data/"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--store", default="Andheri_Lux", help="Store tab name in geometry_sheet.xlsx")
    parser.add_argument("--video", default=None, help="Optional 4-split video path")
    parser.add_argument("--ignore-hours", action="store_true", help="Run outside 11:00-21:00 for testing")
    parser.add_argument("--no-hud", action="store_true", help="Disable live showcase OpenCV window")
    args = parser.parse_args()
    GodseyePipeline(store_name=args.store, video_source=args.video, ignore_hours=args.ignore_hours, show_hud=not args.no_hud).run()
