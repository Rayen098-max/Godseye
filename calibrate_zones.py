"""
Interactive Polygon Zone Calibrator for iVMS-4200 4-Camera Grid:
Captures a snapshot of your 4 cameras and lets you draw zones like:
Door_Entrance, Sleep_Lab, Mattress_1, Recliner_Bed, Recliner_Sofa,
Adjustable_Desk, Chair_Zone, Foot_Massager, Accessories, Touchscreen_TV,
Billing_Counter, Retail_2_Zone.

Saves normalized coordinates to zones_config.json.
"""
import json
import os
import cv2
import numpy as np
from ivms_capture import iVMSScreenCapture

CONFIG_PATH = "zones_config.json"

DEFAULT_ZONES = {
    "Cam1_Entrance": {
        "Door_Entrance": [[0.05, 0.15], [0.45, 0.15], [0.45, 0.85], [0.05, 0.85]],
        "Sleep_Lab": [[0.50, 0.15], [0.95, 0.15], [0.95, 0.85], [0.50, 0.85]],
    },
    "Cam2_Showroom": {
        "Mattress_Zone": [[0.05, 0.10], [0.60, 0.10], [0.60, 0.90], [0.05, 0.90]],
        "Mattress_Recommender_T": [[0.62, 0.15], [0.95, 0.15], [0.95, 0.85], [0.62, 0.85]],
    },
    "Cam3_Experience": {
        "Recliner_Sofa": [[0.05, 0.10], [0.48, 0.10], [0.48, 0.50], [0.05, 0.50]],
        "Recliner_Bed": [[0.50, 0.10], [0.95, 0.10], [0.95, 0.50], [0.50, 0.50]],
        "Adjustable_Desk": [[0.05, 0.52], [0.48, 0.52], [0.48, 0.92], [0.05, 0.92]],
        "Chair_Zone": [[0.50, 0.52], [0.95, 0.52], [0.95, 0.92], [0.50, 0.92]],
    },
    "Cam4_Counter": {
        "Foot_Massager": [[0.05, 0.10], [0.35, 0.10], [0.35, 0.55], [0.05, 0.55]],
        "Accessories": [[0.38, 0.10], [0.70, 0.10], [0.70, 0.55], [0.38, 0.55]],
        "Touchscreen_TV": [[0.72, 0.10], [0.95, 0.10], [0.95, 0.55], [0.72, 0.55]],
        "Billing_Counter": [[0.10, 0.58], [0.90, 0.58], [0.90, 0.95], [0.10, 0.95]],
    },
}


def ensure_zones_config(path: str = CONFIG_PATH) -> dict:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(DEFAULT_ZONES, f, indent=2)
    return DEFAULT_ZONES


def interactive_calibrate():
    cap = iVMSScreenCapture()
    quads = cap.grab_quadrants()
    config = ensure_zones_config()

    print("\n=== AUDI INTERACTIVE ZONE CALIBRATOR ===")
    print("Instructions: Left-click to add polygon points. Press 'n' to save zone & start next, 's' to save all & quit.")

    for cam_name, frame in quads.items():
        while True:
            zone_name = input(f"\n[{cam_name}] Enter zone name to draw (or press Enter to skip camera): ").strip()
            if not zone_name:
                break

            points = []
            h, w = frame.shape[:2]

            def on_mouse(event, x, y, flags, param):
                if event == cv2.EVENT_LBUTTONDOWN:
                    points.append([round(x / w, 4), round(y / h, 4)])

            win_name = f"Calibrate {cam_name} - {zone_name}"
            cv2.namedWindow(win_name)
            cv2.setMouseCallback(win_name, on_mouse)

            while True:
                vis = frame.copy()
                if points:
                    pts = np.array([[int(px * w), int(py * h)] for px, py in points], np.int32)
                    cv2.polylines(vis, [pts], isClosed=len(points) > 2, color=(0, 255, 255), thickness=2)
                    for pt in pts:
                        cv2.circle(vis, tuple(pt), 4, (0, 0, 255), -1)
                cv2.putText(vis, f"Zone: {zone_name} | Click points | 'n'=save | 'r'=reset", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.imshow(win_name, vis)
                key = cv2.waitKey(30) & 0xFF
                if key == ord("r"):
                    points.clear()
                elif key == ord("n") and len(points) >= 3:
                    config.setdefault(cam_name, {})[zone_name] = points
                    print(f"Saved zone '{zone_name}' on {cam_name} ({len(points)} points).")
                    break
                elif key == ord("q"):
                    break
            cv2.destroyWindow(win_name)

    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    print(f"\nAll zones saved to {CONFIG_PATH}!")


if __name__ == "__main__":
    interactive_calibrate()
