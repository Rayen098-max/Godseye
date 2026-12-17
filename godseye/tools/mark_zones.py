"""
One-Camera-at-a-Time Zone Marking Tool (v4):
- Captures every tile from the tablet mirror at full resolution (or loads an image).
- Enlarges one tile at a time inside its video_rect (tilerect), pre-fills OCR label_osd,
  prompts for store_key and camera_key slug, lets you click polygon vertices or drag boxes,
  pick canonical zone names from audit_sops.json, and saves entry + snapshot + fingerprint.
"""
import argparse
import cv2
import numpy as np

from godseye.core.capture import CaptureManager
from godseye.core.clock import read_tile_osd_label
from godseye.core.registry import CANONICAL_ZONE_NAMES, CameraRegistry
from godseye.core.tilerect import tile_px_to_norm_pt

TOOLBAR_H = 82
VIEW_W = 1024
VIEW_H = 576


def main() -> None:
    parser = argparse.ArgumentParser(description="Godseye v4 One-Camera-at-a-Time Zone Marker")
    parser.add_argument("--layout", default="12up", choices=["12up", "4up", "1up"])
    parser.add_argument("--store", default=None, help="Default store_key")
    parser.add_argument("--image", default=None, help="Optional mirror snapshot instead of live tablet")
    args = parser.parse_args()

    reg = CameraRegistry()
    cap = CaptureManager(backend="tablet", layout=args.layout)
    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            raise FileNotFoundError(f"Image not found: {args.image}")
        cf = cap.frame_from_grid_image(img, layout=args.layout)
    else:
        cf = cap.grab()
        if cf is None:
            raise RuntimeError("Could not capture frame from tablet mirror. Ensure USB debugging is active.")

    last_store = args.store or "andheri_lux"
    tile_keys = sorted(cf.tiles.keys())

    print("\n=== GODSEYE v4 CAMERA MARKER (ONE CAMERA AT A TIME) ===")
    for s in sorted({e["store_key"] for e in reg.list_entries()}):
        print("Existing progress:", reg.store_progress(s))

    for tkey in tile_keys:
        tile_bgr = cf.tiles[tkey]
        vrect = cf.video_rects[tkey]
        vx, vy, vw, vh = vrect
        video_crop = tile_bgr[vy : vy + vh, vx : vx + vw] if (vw > 0 and vh > 0) else tile_bgr
        detected_lbl, _ = read_tile_osd_label(video_crop)

        ans = input(f"\n[{tkey}] Mark this tile? (Enter=yes, 's'=skip tile, 'q'=quit): ").strip().lower()
        if ans == "q":
            break
        if ans == "s":
            continue

        store_in = input(f"  store_key [{last_store}]: ").strip()
        store_key = (store_in or last_store).lower().replace(" ", "_")
        last_store = store_key

        default_cam = f"cam_{tkey.split('_')[-1]}"
        cam_key = (input(f"  camera_key slug [{default_cam}]: ").strip() or default_cam).lower().replace(" ", "_")
        lbl_in = input(f"  label_osd [{detected_lbl or cam_key}]: ").strip() or detected_lbl or cam_key

        disp_scale_x = VIEW_W / max(1, vw)
        disp_scale_y = VIEW_H / max(1, vh)
        disp_img = cv2.resize(video_crop, (VIEW_W, VIEW_H))

        sel_zone_idx = 0
        current_pts = []
        saved_zones = []

        def _btn_rects():
            bw = VIEW_W // len(CANONICAL_ZONE_NAMES)
            return [(i * bw + 2, 4, (i + 1) * bw - 2, 38) for i in range(len(CANONICAL_ZONE_NAMES))]

        def on_mouse(event, x, y, flags, param):
            nonlocal sel_zone_idx, current_pts
            if event == cv2.EVENT_LBUTTONDOWN:
                if y < TOOLBAR_H:
                    for i, (x1, y1, x2, y2) in enumerate(_btn_rects()):
                        if x1 <= x <= x2 and y1 <= y <= y2:
                            sel_zone_idx = i
                            return
                else:
                    cy = y - TOOLBAR_H
                    # Normalized inside video_crop (0..1)
                    nx = round(max(0.0, min(1.0, x / VIEW_W)), 4)
                    ny = round(max(0.0, min(1.0, cy / VIEW_H)), 4)
                    current_pts.append([nx, ny])
            elif event == cv2.EVENT_RBUTTONDOWN and len(current_pts) >= 3:
                zname = CANONICAL_ZONE_NAMES[sel_zone_idx]
                saved_zones.append({"name": zname, "polygon": list(current_pts)})
                current_pts.clear()
                print(f"    + Added zone '{zname}'")

        win = f"Mark {store_key}/{cam_key} ({tkey})"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, VIEW_W, TOOLBAR_H + VIEW_H)
        cv2.setMouseCallback(win, on_mouse)

        while True:
            canvas = np.zeros((TOOLBAR_H + VIEW_H, VIEW_W, 3), dtype=np.uint8)
            canvas[0:TOOLBAR_H, :] = (24, 24, 30)
            vis = disp_img.copy()

            for z in saved_zones:
                pts = np.array([[int(p[0] * VIEW_W), int(p[1] * VIEW_H)] for p in z["polygon"]], np.int32)
                col = (0, 0, 255) if z["name"] == "Door" else (255, 140, 0)
                cv2.polylines(vis, [pts], True, col, 2)
                cv2.putText(vis, z["name"], tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)

            if current_pts:
                pts = np.array([[int(p[0] * VIEW_W), int(p[1] * VIEW_H)] for p in current_pts], np.int32)
                cv2.polylines(vis, [pts], len(pts) > 2, (0, 255, 255), 2)
                for pt in pts:
                    cv2.circle(vis, tuple(pt), 4, (0, 255, 0), -1)

            canvas[TOOLBAR_H:, :] = vis
            for i, ((zname), (bx1, by1, bx2, by2)) in enumerate(zip(CANONICAL_ZONE_NAMES, _btn_rects())):
                sel = i == sel_zone_idx
                cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (0, 200, 255) if sel else (55, 55, 65), -1)
                short = zname.replace("Mattress Recommender T", "MR_T").replace("Touchscreen TV", "TouchTV")[:11]
                cv2.putText(canvas, short, (bx1 + 3, by1 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 0, 0) if sel else (235, 235, 235), 1)

            cv2.putText(
                canvas,
                "LeftClick=vertex | RightClick or 'c'=close polygon | 'z'=undo | 's'/ENTER=save camera | 'q'=skip",
                (10, 66),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (220, 220, 220),
                1,
            )
            cv2.imshow(win, canvas)
            k = cv2.waitKey(25) & 0xFF
            if k == ord("q"):
                saved_zones.clear()
                break
            elif k == ord("c") and len(current_pts) >= 3:
                zname = CANONICAL_ZONE_NAMES[sel_zone_idx]
                saved_zones.append({"name": zname, "polygon": list(current_pts)})
                current_pts.clear()
            elif k == ord("z"):
                if current_pts:
                    current_pts.pop()
                elif saved_zones:
                    saved_zones.pop()
            elif k in (ord("s"), 13):
                if len(current_pts) >= 3:
                    zname = CANONICAL_ZONE_NAMES[sel_zone_idx]
                    saved_zones.append({"name": zname, "polygon": list(current_pts)})
                    current_pts.clear()
                break

        cv2.destroyWindow(win)
        if saved_zones:
            entry = reg.save_camera(store_key, cam_key, tile_bgr, saved_zones, label_osd=lbl_in, video_rect=vrect)
            print(f"  [SAVED] {store_key}/{cam_key} v{entry['version']} ({len(saved_zones)} zones)")
            print("  Progress:", reg.store_progress(store_key))


if __name__ == "__main__":
    main()
