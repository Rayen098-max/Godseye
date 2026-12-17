"""
Interactive Tablet App Control Calibrator for Bilbo (v4):
Grabs one mirror frame from the connected USB tablet, detects foreground Android package
via ADB, and lets you click/drag controls in tablet pixel coordinates into bilbo.json.
"""
import argparse
import time
import cv2
import numpy as np

from godseye.bots.bilbo import DEFAULT_CONFIG as BILBO_DEFAULTS
from godseye.core.config import BotConfigView
from godseye.core.tablet_link import TabletLink

STEPS = [
    ("play_pause_xy", "point", "Click PLAY / PAUSE button on tablet screen"),
    ("playback_tab_xy", "point", "Click REMOTE PLAYBACK tab/button ('s' to skip)"),
    ("layout_12up_xy", "point", "Click 12-UP layout button ('s' to skip)"),
    ("layout_4up_xy", "point", "Click 4-UP layout button ('s' to skip)"),
    ("layout_1up_xy", "point", "Click 1-UP layout button ('s' to skip)"),
    ("speed_1", "point", "Click speed 1x ('s' to skip)"),
    ("speed_2", "point", "Click speed 2x ('s' to skip)"),
    ("speed_4", "point", "Click speed 4x ('s' to skip)"),
    ("speed_8", "point", "Click speed 8x ('s' to skip)"),
    ("timeline_bar_bbox", "rect", "Drag across the TIMELINE SEEK BAR"),
    ("grid_roi_norm", "norm_rect", "Drag around the camera GRID area (excluding app toolbars, 's' to keep full screen)"),
]

TOOLBAR_H = 52
CANVAS_W = 1280
CANVAS_H = 720


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default=None, help="Optional tablet screenshot instead of live ADB stream")
    args = parser.parse_args()

    cfg_view = BotConfigView("bilbo", defaults=BILBO_DEFAULTS)
    data = cfg_view.get_all()

    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            raise FileNotFoundError(args.image)
        pkg = data.get("tablet_app_package", "")
    else:
        link = TabletLink(max_width=1920)
        if not link.connect():
            raise RuntimeError(f"Tablet not connected: {link._last_error}")
        time.sleep(0.8)
        res = link.latest_frame()
        if res is None:
            link.disconnect()
            raise RuntimeError("Connected to tablet but received no decoded H.264 frame yet.")
        img, _ = res
        pkg = link.foreground_package()
        link.disconnect()

    if pkg:
        data["tablet_app_package"] = pkg
        print(f"Detected foreground Android package: {pkg}")

    src_h, src_w = img.shape[:2]
    disp_img = cv2.resize(img, (CANVAS_W, CANVAS_H))
    sx, sy = src_w / CANVAS_W, src_h / CANVAS_H

    idx = 0
    dragging = False
    drag_start = (0, 0)
    drag_curr = (0, 0)

    def on_mouse(event, x, y, flags, param):
        nonlocal idx, dragging, drag_start, drag_curr
        if idx >= len(STEPS):
            return
        cy = y - TOOLBAR_H
        if cy < 0:
            return
        key_name, kind, _ = STEPS[idx]
        tx, ty = int(x * sx), int(cy * sy)

        if kind == "point" and event == cv2.EVENT_LBUTTONDOWN:
            if key_name.startswith("speed_"):
                spd = key_name.split("_", 1)[1]
                data["tablet_controls"].setdefault("speed_buttons", {})[spd] = [tx, ty]
            else:
                data["tablet_controls"][key_name] = [tx, ty]
            print(f"[SAVED] {key_name} = {[tx, ty]}")
            idx += 1
        elif kind in ("rect", "norm_rect"):
            if event == cv2.EVENT_LBUTTONDOWN:
                dragging = True
                drag_start = (x, cy)
                drag_curr = (x, cy)
            elif event == cv2.EVENT_MOUSEMOVE and dragging:
                drag_curr = (x, max(0, min(CANVAS_H - 1, cy)))
            elif event == cv2.EVENT_LBUTTONUP and dragging:
                dragging = False
                x1, y1 = min(drag_start[0], x), min(drag_start[1], cy)
                x2, y2 = max(drag_start[0], x), max(drag_start[1], cy)
                if kind == "rect":
                    val = [int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy)]
                else:
                    val = [round(x1 / CANVAS_W, 4), round(y1 / CANVAS_H, 4), round(x2 / CANVAS_W, 4), round(y2 / CANVAS_H, 4)]
                data["tablet_controls"][key_name] = val
                print(f"[SAVED] {key_name} = {val}")
                idx += 1

    win = "Bilbo Tablet Control Calibrator ('s'=skip, 'q'=save & quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, CANVAS_W, TOOLBAR_H + CANVAS_H)
    cv2.setMouseCallback(win, on_mouse)

    while idx < len(STEPS):
        canvas = np.zeros((TOOLBAR_H + CANVAS_H, CANVAS_W, 3), dtype=np.uint8)
        canvas[0:TOOLBAR_H, :] = (24, 24, 30)
        grid = disp_img.copy()
        if dragging:
            cv2.rectangle(grid, drag_start, drag_curr, (0, 255, 0), 2)
        canvas[TOOLBAR_H:, :] = grid
        _, _, prompt = STEPS[idx]
        cv2.putText(canvas, f"Step {idx+1}/{len(STEPS)}: {prompt} | 's'=skip 'q'=quit", (12, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2)
        cv2.imshow(win, canvas)
        k = cv2.waitKey(25) & 0xFF
        if k == ord("q"):
            break
        elif k == ord("s"):
            idx += 1

    cv2.destroyAllWindows()
    cfg_view.save(data)
    print(f"Saved Bilbo tablet controls to {cfg_view.path}")


if __name__ == "__main__":
    main()
