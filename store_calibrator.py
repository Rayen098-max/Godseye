"""
GODSEYE Real-Time Drag-and-Drop Store Calibration Studio:
1. Auto-navigates to iVMS-4200 (or loads a paused screenshot/video) so you can mark
   everything right on the paused 4-camera grid (Camera_08, Camera_09, Camera_10, Camera_11).
2. Click any category pill on the top toolbar, then DRAG boxes with your mouse in real time:
   - [RED]    Door (entry/exit trigger)
   - [BLUE]   Store Objects (Bedding/Mattress, Chair & Desk, Massage Recliner,
              Sleep Lab, Foot Massager, Billing Counter, Touchscreen TV, Accessories)
   - [YELLOW] CRE Suit (drag over CRE wearing Blue Coat or Dark Blue T-shirt)
3. Hotkeys:
   - 'r' : Re-capture / refresh paused iVMS-4200 screen
   - 'z' : Undo last drawn box
   - 'c' : Rename last drawn box in terminal
   - 's' or ENTER : Save everything to geometry_sheet.xlsx (store tab) and exit
   - 'q' : Quit without saving

Usage:
    python store_calibrator.py --store Andheri_Lux
    python store_calibrator.py --store Andheri_Lux --image "paused_screen.jpg"
"""
import argparse
import time
from typing import List, Dict, Any
import cv2
import numpy as np
from ivms_capture import iVMSScreenCapture
from geometry_sheet import GeometrySheetManager

CAMERAS = iVMSScreenCapture.CAMERA_NAMES
TOOLBAR_H = 74
CANVAS_W = 1280
CANVAS_H = 720  # 2x2 video grid height (total window = 1280 x 794)

# Toolbar palette definitions: (Short Label, Element_Type, Prefix, BGR Color)
PALETTE = [
    ("Door", "DOOR", "Door_Entrance", (0, 0, 255)),
    ("Bedding", "ZONE", "Bedding", (255, 110, 0)),
    ("Chair&Desk", "ZONE", "Chair_Desk", (255, 110, 0)),
    ("Recliner", "ZONE", "Massage_Recliner", (255, 110, 0)),
    ("SleepLab", "ZONE", "Sleep_Lab", (255, 110, 0)),
    ("MattressRec", "ZONE", "Mattress_Rec_T", (255, 110, 0)),
    ("FootMassagr", "ZONE", "Foot_Massager", (255, 110, 0)),
    ("Billing", "ZONE", "Billing_Counter", (255, 110, 0)),
    ("TouchTV", "ZONE", "Touchscreen_TV", (255, 110, 0)),
    ("Accessories", "ZONE", "Accessories", (255, 110, 0)),
    ("CRE Suit", "CRE_SUIT", "CRE_Blue_Uniform", (0, 235, 255)),
]


def extract_torso_hsv(frame_bgr: np.ndarray, rect_xyxy) -> np.ndarray:
    x1, y1, x2, y2 = rect_xyxy
    crop = frame_bgr[min(y1, y2) : max(y1, y2), min(x1, x2) : max(x1, x2)]
    if crop.size == 0:
        return np.zeros((256,), dtype=np.float32)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist.flatten()


def grab_base_image(image_path: str = None, video_path: str = None) -> np.ndarray:
    if image_path:
        img = cv2.imread(image_path)
        if img is None:
            raise RuntimeError(f"Could not read image: {image_path}")
        return cv2.resize(img, (CANVAS_W, CANVAS_H))
    if video_path:
        cap = cv2.VideoCapture(video_path)
        ret, img = cap.read()
        cap.release()
        if not ret:
            raise RuntimeError(f"Could not read video: {video_path}")
        return cv2.resize(img, (CANVAS_W, CANVAS_H))

    print("Navigating to iVMS-4200 window in 2 seconds... (make sure your paused 4-camera view is visible)")
    time.sleep(2.0)
    full_bgr, _ = iVMSScreenCapture().grab_full_and_quadrants()
    return cv2.resize(full_bgr, (CANVAS_W, CANVAS_H))


def point_to_camera(x: int, y_grid: int):
    mid_x, mid_y = CANVAS_W // 2, CANVAS_H // 2
    col = 0 if x < mid_x else 1
    row = 0 if y_grid < mid_y else 1
    cam_idx = row * 2 + col
    ox, oy = col * mid_x, row * mid_y
    return CAMERAS[cam_idx], ox, oy, mid_x, mid_y


class RealTimeBoxCalibrator:
    def __init__(self, store_name: str, image_path: str = None, video_path: str = None):
        self.store_name = store_name
        self.image_path = image_path
        self.video_path = video_path
        self.geo = GeometrySheetManager()
        self.geo.ensure_store_tab(store_name)

        self.base_grid = grab_base_image(image_path, video_path)
        self.selected_idx = 1  # Default: Bedding (Blue)
        self.boxes: List[Dict[str, Any]] = []
        self.counters: Dict[str, int] = {}
        self.dragging = False
        self.drag_start = (0, 0)
        self.drag_curr = (0, 0)
        self._load_existing_boxes()

    def _load_existing_boxes(self):
        try:
            existing = self.geo.load_store_geometry(self.store_name)
        except Exception:
            return
        mid_x, mid_y = CANVAS_W // 2, CANVAS_H // 2
        cam_offsets = {CAMERAS[0]: (0, 0), CAMERAS[1]: (mid_x, 0), CAMERAS[2]: (0, mid_y), CAMERAS[3]: (mid_x, mid_y)}

        for etype_key, etype, color in [("doors", "DOOR", (0, 0, 255)), ("zones", "ZONE", (255, 110, 0))]:
            for cam, items in existing.get(etype_key, {}).items():
                if cam not in cam_offsets:
                    continue
                ox, oy = cam_offsets[cam]
                for ename, poly in items.items():
                    xs = [int(p[0] * mid_x) + ox for p in poly]
                    ys = [int(p[1] * mid_y) + oy for p in poly]
                    self.boxes.append({
                        "cam": cam, "etype": etype, "name": ename, "notes": etype,
                        "color": color, "rect": (min(xs), min(ys), max(xs), max(ys)),
                        "poly_norm": poly, "hsv": None,
                    })

    def _button_rects(self):
        btn_w = CANVAS_W // len(PALETTE)
        rects = []
        for i in range(len(PALETTE)):
            x1 = i * btn_w + 3
            x2 = (i + 1) * btn_w - 3
            rects.append((x1, 6, x2, 42))
        return rects

    def on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            if y < TOOLBAR_H:
                for i, (bx1, by1, bx2, by2) in enumerate(self._button_rects()):
                    if bx1 <= x <= bx2 and by1 <= y <= by2:
                        self.selected_idx = i
                        return
            else:
                self.dragging = True
                self.drag_start = (x, y - TOOLBAR_H)
                self.drag_curr = (x, y - TOOLBAR_H)

        elif event == cv2.EVENT_MOUSEMOVE and self.dragging:
            self.drag_curr = (x, max(0, min(CANVAS_H - 1, y - TOOLBAR_H)))

        elif event == cv2.EVENT_LBUTTONUP and self.dragging:
            self.dragging = False
            x1, y1 = self.drag_start
            x2, y2 = self.drag_curr
            rx1, rx2 = min(x1, x2), max(x1, x2)
            ry1, ry2 = min(y1, y2), max(y1, y2)
            if (rx2 - rx1) < 12 or (ry2 - ry1) < 12:
                return

            cx, cy = (rx1 + rx2) // 2, (ry1 + ry2) // 2
            cam, ox, oy, qw, qh = point_to_camera(cx, cy)
            # Clamp box inside that camera quadrant
            qx1, qx2 = max(ox, rx1), min(ox + qw - 1, rx2)
            qy1, qy2 = max(oy, ry1), min(oy + qh - 1, ry2)

            label, etype, prefix, color = PALETTE[self.selected_idx]
            self.counters[prefix] = self.counters.get(prefix, 0) + 1
            ename = f"{prefix}_{self.counters[prefix]}"

            nx1, ny1 = round((qx1 - ox) / qw, 4), round((qy1 - oy) / qh, 4)
            nx2, ny2 = round((qx2 - ox) / qw, 4), round((qy2 - oy) / qh, 4)
            poly_norm = [[nx1, ny1], [nx2, ny1], [nx2, ny2], [nx1, ny2]]

            hsv_list = None
            if etype == "CRE_SUIT":
                hsv_list = extract_torso_hsv(self.base_grid, (qx1, qy1, qx2, qy2)).tolist()

            self.boxes.append({
                "cam": cam, "etype": etype, "name": ename, "notes": label,
                "color": color, "rect": (qx1, qy1, qx2, qy2), "poly_norm": poly_norm, "hsv": hsv_list,
            })
            print(f"[ADDED] {cam} | {etype} | {ename}")

    def render(self) -> np.ndarray:
        canvas = np.zeros((TOOLBAR_H + CANVAS_H, CANVAS_W, 3), dtype=np.uint8)
        canvas[0:TOOLBAR_H, :] = (28, 28, 32)
        grid = self.base_grid.copy()

        # Quadrant dividers + camera badges
        mid_x, mid_y = CANVAS_W // 2, CANVAS_H // 2
        cv2.line(grid, (mid_x, 0), (mid_x, CANVAS_H), (200, 200, 200), 2)
        cv2.line(grid, (0, mid_y), (CANVAS_W, mid_y), (200, 200, 200), 2)
        for cam, (ox, oy) in zip(CAMERAS, [(0, 0), (mid_x, 0), (0, mid_y), (mid_x, mid_y)]):
            cv2.putText(grid, cam, (ox + 10, oy + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Draw saved boxes
        for b in self.boxes:
            x1, y1, x2, y2 = b["rect"]
            cv2.rectangle(grid, (x1, y1), (x2, y2), b["color"], 2)
            cv2.rectangle(grid, (x1, max(0, y1 - 18)), (min(CANVAS_W, x1 + 145), y1), b["color"], -1)
            cv2.putText(grid, b["name"], (x1 + 4, max(13, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)

        # Draw live dragging rectangle
        if self.dragging:
            _, _, _, color = PALETTE[self.selected_idx]
            cv2.rectangle(grid, self.drag_start, self.drag_curr, color, 2)

        canvas[TOOLBAR_H:, :] = grid

        # Toolbar category buttons
        for i, ((label, _, _, color), (bx1, by1, bx2, by2)) in enumerate(zip(PALETTE, self._button_rects())):
            is_sel = i == self.selected_idx
            bg = color if is_sel else (55, 55, 62)
            txt_col = (0, 0, 0) if is_sel else (240, 240, 240)
            cv2.rectangle(canvas, (bx1, by1), (bx2, by2), bg, -1)
            cv2.rectangle(canvas, (bx1, by1), (bx2, by2), color, 2)
            cv2.putText(canvas, label, (bx1 + 5, by1 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.43, txt_col, 1)

        help_bar = f"Store: {self.store_name} | Click Pill & DRAG Box | 'z'=Undo | 'c'=Rename Last | 'r'=Refresh iVMS | 's'/ENTER=Save to Excel | 'q'=Quit"
        cv2.putText(canvas, help_bar, (10, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (210, 210, 210), 1)
        return canvas

    def save_all(self):
        for b in self.boxes:
            self.geo.upsert_element(
                self.store_name, b["cam"], b["etype"], b["name"],
                polygon_coords=b["poly_norm"], cre_hsv_sig=b["hsv"], notes=b["notes"]
            )
        print(f"\n[SAVED] {len(self.boxes)} items saved to tab '{self.store_name}' in geometry_sheet.xlsx!")

    def run(self):
        win = f"GODSEYE Real-Time Drag Box Studio - {self.store_name}"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, CANVAS_W, TOOLBAR_H + CANVAS_H)
        cv2.setMouseCallback(win, self.on_mouse)

        while True:
            cv2.imshow(win, self.render())
            key = cv2.waitKey(20) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("z") and self.boxes:
                removed = self.boxes.pop()
                print(f"[UNDO] Removed {removed['name']}")
            elif key == ord("c") and self.boxes:
                new_name = input(f"Rename '{self.boxes[-1]['name']}' to: ").strip()
                if new_name:
                    self.boxes[-1]["name"] = new_name
            elif key == ord("r"):
                self.base_grid = grab_base_image(self.image_path, self.video_path)
            elif key in (ord("s"), 13):  # 's' or ENTER
                self.save_all()
                break

        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--store", default="Andheri_Lux", help="Store tab name in geometry_sheet.xlsx")
    parser.add_argument("--image", default=None, help="Optional paused camera screenshot")
    parser.add_argument("--video", default=None, help="Optional demo video path")
    args = parser.parse_args()
    RealTimeBoxCalibrator(args.store, args.image, args.video).run()
