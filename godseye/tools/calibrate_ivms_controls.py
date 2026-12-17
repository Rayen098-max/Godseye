"""
Interactive iVMS-4200 Playback UI Control Calibrator for Bilbo:
Captures the iVMS-4200 window (or loads a screenshot) and lets you click/drag
the exact screen coordinates for:
  1. Play/Pause button
  2. Remote Playback tab
  3. Speed buttons: 1x, 2x, 4x, 8x, 16x
  4. Timeline seek bar (drag rectangle)

Saves coordinates directly into godseye/configs/bilbo.json and optionally stores
the iVMS password in Windows Credential Manager via keyring.
"""
import argparse
import getpass
import time
import cv2
import numpy as np

from godseye.bots.bilbo import DEFAULT_CONFIG as BILBO_DEFAULTS
from godseye.core.capture import bring_ivms_to_front, check_ivms_foreground
from godseye.core.config import BotConfigView
from ivms_capture import iVMSScreenCapture

STEPS = [
    ("play_pause_xy", "point", "Click the PLAY / PAUSE button"),
    ("remote_playback_tab_xy", "point", "Click the REMOTE PLAYBACK tab"),
    ("speed_down_xy", "point", "Click SLOW-DOWN (<<) button"),
    ("speed_up_xy", "point", "Click FAST-FORWARD (>>) button"),
    ("timeline_bar_bbox", "rect", "Drag across the TIMELINE SEEK BAR"),
]

TOOLBAR_H = 52
CANVAS_W = 1280
CANVAS_H = 720


def _capture_ivms_or_countdown() -> tuple[np.ndarray, dict]:
    rect = bring_ivms_to_front("iVMS-4200")
    fg_ok, fg_title = check_ivms_foreground("iVMS-4200")
    if not rect or not fg_ok:
        print(f"\n[!] Could not auto-focus iVMS-4200 (current foreground: {fg_title}).")
        print("Please click on the iVMS-4200 window within 4 seconds...")
        for s in range(4, 0, -1):
            print(f"  Capturing in {s}s...", flush=True)
            time.sleep(1.0)
        rect = bring_ivms_to_front("iVMS-4200") or iVMSScreenCapture().focus_ivms_window()

    import mss
    with mss.MSS() as sct:
        raw = np.array(sct.grab(rect))
    img = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
    return img, rect


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default=None, help="Optional screenshot instead of live iVMS-4200 window")
    parser.add_argument("--set-vault", action="store_true", help="Prompt to save iVMS password in Windows Credential Manager")
    parser.add_argument("--only-speed-down", action="store_true", help="Only click the Slow-Down (<<) button while keeping existing coords")
    args = parser.parse_args()

    active_steps = [("speed_down_xy", "point", "Click SLOW-DOWN (<<) button")] if args.only_speed_down else STEPS

    cfg_view = BotConfigView("bilbo", defaults=BILBO_DEFAULTS)
    data = cfg_view.get_all()

    if args.set_vault:
        user = input("iVMS-4200 username: ").strip()
        if user:
            pwd = getpass.getpass("iVMS-4200 password (stored in Windows Credential Manager): ")
            import keyring
            keyring.set_password(data.get("vault_service_name", "Godseye-iVMS-4200"), user, pwd)
            data["vault_username"] = user
            cfg_view.save(data)
            print(f"Saved credentials for '{user}' in Windows Credential Manager.")

    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {args.image}")
        rect = {"left": 0, "top": 0, "width": img.shape[1], "height": img.shape[0]}
    else:
        img, rect = _capture_ivms_or_countdown()

    src_h, src_w = img.shape[:2]
    disp_img = cv2.resize(img, (CANVAS_W, CANVAS_H))
    sx = src_w / CANVAS_W
    sy = src_h / CANVAS_H

    idx = 0
    dragging = False
    drag_start = (0, 0)
    drag_curr = (0, 0)

    def _to_screen(cx: int, cy_grid: int) -> tuple[int, int]:
        abs_x = int(rect["left"] + cx * sx)
        abs_y = int(rect["top"] + cy_grid * sy)
        return abs_x, abs_y

    def on_mouse(event, x, y, flags, param):
        nonlocal idx, dragging, drag_start, drag_curr
        if idx >= len(active_steps):
            return
        cy = y - TOOLBAR_H
        if cy < 0:
            return
        key_name, kind, _ = active_steps[idx]

        if kind == "point" and event == cv2.EVENT_LBUTTONDOWN:
            abs_x, abs_y = _to_screen(x, cy)
            data["ui_controls"][key_name] = [abs_x, abs_y]
            print(f"[SAVED] {key_name} = {[abs_x, abs_y]}")
            idx += 1
        elif kind == "rect":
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
                ax1, ay1 = _to_screen(x1, y1)
                ax2, ay2 = _to_screen(x2, y2)
                bbox = [ax1, ay1, ax2, ay2]
                data["ui_controls"][key_name] = bbox
                print(f"[SAVED] {key_name} = {bbox}")
                idx += 1

    win = "Bilbo iVMS-4200 Control Calibrator ('r'=recapture, 's'=skip, 'q'=save & quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, CANVAS_W, TOOLBAR_H + CANVAS_H)
    cv2.setMouseCallback(win, on_mouse)

    while idx < len(active_steps):
        canvas = np.zeros((TOOLBAR_H + CANVAS_H, CANVAS_W, 3), dtype=np.uint8)
        canvas[0:TOOLBAR_H, :] = (24, 24, 30)
        grid = disp_img.copy()
        if dragging:
            cv2.rectangle(grid, drag_start, drag_curr, (0, 255, 0), 2)
        canvas[TOOLBAR_H:, :] = grid

        _, _, prompt = active_steps[idx]
        cv2.putText(
            canvas,
            f"Step {idx+1}/{len(active_steps)}: {prompt} | 'r'=Recapture iVMS  's'=Skip  'q'=Save&Quit",
            (12, 33),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (0, 255, 255),
            2,
        )
        cv2.imshow(win, canvas)
        k = cv2.waitKey(25) & 0xFF
        if k == ord("q"):
            break
        elif k == ord("s"):
            idx += 1
        elif k == ord("r") and not args.image:
            img, rect = _capture_ivms_or_countdown()
            src_h, src_w = img.shape[:2]
            disp_img = cv2.resize(img, (CANVAS_W, CANVAS_H))
            sx = src_w / CANVAS_W
            sy = src_h / CANVAS_H

    cv2.destroyAllWindows()
    cfg_view.save(data)
    print(f"Bilbo UI config written to {cfg_view.path}")


if __name__ == "__main__":
    main()
