"""
Crowd-Analysis Style Store Analytics Visualizer:
Inspired by https://github.com/lewjiayi/Crowd-Analysis
Generates 3 visual analytical outputs from processed_data/:
  1. Movement Tracks (Gradient Optical-Flow style customer paths across the 4 cameras)
  2. Stationary Location Heatmap (COLORMAP_JET dwell hotspots over products)
  3. Store Traffic & Interaction Timeline Graph (Customers vs. CRE Interactions vs. Peak Occupancy)

Usage:
    python crowd_visualizer.py
    python crowd_visualizer.py --show
"""
import os
import csv
import math
import argparse
from datetime import datetime
from typing import Tuple
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.dates as mdates

PROCESSED_DIR = "processed_data"
MOVEMENT_CSV = os.path.join(PROCESSED_DIR, "movement_data.csv")
CROWD_CSV = os.path.join(PROCESSED_DIR, "crowd_data.csv")
BG_FRAME_PATH = os.path.join(PROCESSED_DIR, "reference_grid.jpg")


def rect_distance(rect1: Tuple[float, float, float, float], rect2: Tuple[float, float, float, float]) -> float:
    """Exact edge-to-edge Euclidean distance between two bounding boxes (from Crowd-Analysis util.py)."""
    x1, y1, x1b, y1b = rect1
    x2, y2, x2b, y2b = rect2
    left = x2b < x1
    right = x1b < x2
    bottom = y2b < y1
    top = y1b < y2
    if top and left:
        return float(np.hypot(x1 - x2b, y1b - y2))
    elif left and bottom:
        return float(np.hypot(x1 - x2b, y1 - y2b))
    elif bottom and right:
        return float(np.hypot(x1b - x2, y1 - y2b))
    elif right and top:
        return float(np.hypot(x1b - x2, y1b - y2))
    elif left:
        return float(x1 - x2b)
    elif right:
        return float(x2 - x1b)
    elif bottom:
        return float(y1 - y2b)
    elif top:
        return float(y2 - y1b)
    return 0.0


def _gradient_color_bgr(c1: Tuple[int, int, int], c2: Tuple[int, int, int], steps: int, idx: int) -> Tuple[int, int, int]:
    if steps <= 0:
        return c1
    ratio = idx / steps
    return tuple(int(c1[k] + (c2[k] - c1[k]) * ratio) for k in range(3))


def generate_tracks_and_heatmap(show_windows: bool = False):
    """Generates Crowd-Analysis gradient Movement Tracks & Stationary Location Heatmap."""
    if not os.path.exists(MOVEMENT_CSV) or not os.path.exists(BG_FRAME_PATH):
        print("No movement_data.csv or reference_grid.jpg found yet. Run audi_pipeline.py first.")
        return

    tracks = []
    with open(MOVEMENT_CSV, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            coords = row[3:]
            if len(coords) >= 4:
                pts = [[int(float(coords[i])), int(float(coords[i + 1]))] for i in range(0, len(coords) - 1, 2)]
                tracks.append(pts)

    base = cv2.imread(BG_FRAME_PATH)
    if base is None:
        return
    tracks_frame = base.copy()
    heatmap_frame = base.copy()
    h, w = base.shape[:2]

    stationary_dist = w * 0.03
    stationary_points = []
    movement_points = []

    for movement in tracks:
        temp_pts = [movement[0]]
        anchor = movement[0]
        dwell_ticks = 0
        for pt in movement[1:]:
            if math.hypot(anchor[0] - pt[0], anchor[1] - pt[1]) < stationary_dist:
                dwell_ticks += 1
            else:
                temp_pts.append(pt)
                if dwell_ticks >= 3:
                    stationary_points.append((anchor, dwell_ticks))
                anchor = pt
                dwell_ticks = 0
        if dwell_ticks >= 3:
            stationary_points.append((anchor, dwell_ticks))
        movement_points.append(temp_pts)

    # 1. Draw Gradient Movement Tracks (Blue -> Orange)
    c_start_bgr = (255, 96, 0)
    c_end_bgr = (0, 128, 255)
    for track in movement_points:
        for i in range(len(track) - 1):
            col = _gradient_color_bgr(c_start_bgr, c_end_bgr, len(track) - 1, i)
            cv2.line(tracks_frame, tuple(track[i]), tuple(track[i + 1]), col, 2)

    # 2. Build Stationary Dwell Heatmap (COLORMAP_JET)
    heatmap = np.zeros((h, w), dtype=np.float32)
    max_radius = int(w * 0.05)
    for (sx, sy), ticks in stationary_points:
        intensity = min(1.0, ticks / 30.0)
        cv2.circle(heatmap, (int(sx), int(sy)), max_radius, float(intensity * 180), -1)

    if np.max(heatmap) > 0:
        heatmap_u8 = np.clip(heatmap, 0, 255).astype(np.uint8)
        heatmap_u8 = cv2.GaussianBlur(heatmap_u8, (31, 31), 0)
        colored = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
        mask = heatmap_u8 > 10
        heatmap_frame[mask] = cv2.addWeighted(colored, 0.70, heatmap_frame, 0.30, 0)[mask]

    tracks_out = os.path.join(PROCESSED_DIR, "movement_tracks.png")
    heat_out = os.path.join(PROCESSED_DIR, "stationary_heatmap.png")
    cv2.imwrite(tracks_out, tracks_frame)
    cv2.imwrite(heat_out, heatmap_frame)
    print(f"Saved: {tracks_out} & {heat_out}")

    if show_windows:
        cv2.imshow("GODSEYE - Customer Movement Tracks", tracks_frame)
        cv2.imshow("GODSEYE - Stationary Location Heatmap", heatmap_frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def generate_timeline_graph():
    """Generates Crowd-Analysis timeline chart: Customers vs. CRE Interactions vs. Peak Occupancy."""
    if not os.path.exists(CROWD_CSV):
        return

    times, cust_counts, cre_counts, interaction_counts, peak_flags = [], [], [], [], []
    with open(CROWD_CSV, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if len(row) < 5:
                continue
            times.append(datetime.fromisoformat(row[0]))
            cust_counts.append(int(row[1]))
            cre_counts.append(int(row[2]))
            interaction_counts.append(int(row[3]))
            peak_flags.append(bool(int(row[4])))

    if not times:
        return

    fig, ax = plt.subplots(figsize=(11, 5))
    max_h = max(max(cust_counts, default=1), max(interaction_counts, default=1), 1)
    for i in range(len(times) - 1):
        if peak_flags[i]:
            w_num = mdates.date2num(times[i + 1]) - mdates.date2num(times[i])
            ax.add_patch(patches.Rectangle((mdates.date2num(times[i]), 0), w_num, max_h * 0.15, facecolor="red", alpha=0.35))

    l1, = ax.plot(times, cust_counts, linewidth=2.5, color="green", label="Active Customers (Green)")
    l2, = ax.plot(times, cre_counts, linewidth=2.0, color="gold", label="Active CREs (Yellow)")
    l3, = ax.plot(times, interaction_counts, linewidth=2.2, color="blue", label="Active Interactions (CRE/Object)")
    peak_patch = patches.Patch(color="red", alpha=0.35, label="Peak Occupancy (Multiple Customers)")

    ax.set_title("GODSEYE Store Traffic, CRE Engagement & Peak Occupancy Timeline")
    ax.set_xlabel("Time")
    ax.set_ylabel("Count")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
    ax.legend(handles=[l1, l2, l3, peak_patch], loc="upper left")
    fig.autofmt_xdate()
    plt.tight_layout()

    graph_out = os.path.join(PROCESSED_DIR, "store_timeline_graph.png")
    plt.savefig(graph_out, dpi=150)
    plt.close(fig)
    print(f"Saved: {graph_out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--show", action="store_true", help="Display OpenCV windows interactively")
    args = parser.parse_args()
    generate_tracks_and_heatmap(show_windows=args.show)
    generate_timeline_graph()
