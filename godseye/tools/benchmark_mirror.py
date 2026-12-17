"""
Section 10 Four-Run Tablet Mirror Benchmark:
  Run 1: 12-up, mirror 1920, grid pass 960x576
  Run 2: 12-up, mirror 1920, grid pass 1280x768
  Run 3: 4-up,  mirror 1920, tile pass 640x384 at 2x
  Run 4: 1-up,  mirror 1920, tile pass 640x384 at 2x

Records grabs/s, decode share %, inference ms, achieved content fps/camera, and tablet battery/temp.
Outputs processed_data/benchmark_mirror.json and processed_data/benchmark_mirror.md.
"""
import argparse
import json
import os
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
import psutil

from godseye.core.capture import CaptureManager
from godseye.core.tablet_link import TabletLink

FOUR_RUN_SPEC = [
    {"run": 1, "name": "12up_mirror1920_grid960", "layout": "12up", "mirror_w": 1920, "imgsz": (960, 576), "mode": "grid", "speed": 8.0},
    {"run": 2, "name": "12up_mirror1920_grid1280", "layout": "12up", "mirror_w": 1920, "imgsz": (1280, 768), "mode": "grid", "speed": 8.0},
    {"run": 3, "name": "4up_mirror1920_tile640_2x", "layout": "4up", "mirror_w": 1920, "imgsz": (640, 384), "mode": "tile", "speed": 2.0},
    {"run": 4, "name": "1up_mirror1920_tile640_2x", "layout": "1up", "mirror_w": 1920, "imgsz": (640, 384), "mode": "tile", "speed": 2.0},
]


def run_benchmark_case(
    spec: Dict[str, Any],
    model,
    duration_sec: float,
    offline_image: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    link = None if offline_image is not None else TabletLink(max_width=spec["mirror_w"])
    if link is not None:
        if not link.connect():
            raise RuntimeError(f"Tablet link failed for Run {spec['run']}: {link._last_error}")

    cap = CaptureManager(backend="tablet", layout=spec["layout"], tablet_link=link)
    proc = psutil.Process(os.getpid())
    proc.cpu_percent(interval=None)

    grabs = 0
    inferences = 0
    inf_ms: List[float] = []
    cpu_samples: List[float] = []
    ram_samples: List[float] = []
    # Ultralytics imgsz expects int or (h, w); warmup 2 iterations so OpenVINO compile doesn't skew Run 1
    imgsz_arg = max(spec["imgsz"])
    warmup_img = np.zeros((384, 640, 3), dtype=np.uint8)
    for _ in range(2):
        model.predict(warmup_img, classes=[0], imgsz=imgsz_arg, verbose=False)

    t0 = time.time()
    dec_start = link._decode_time_sec if link is not None else 0.0

    try:
        while (time.time() - t0) < duration_sec:
            cf = cap.frame_from_grid_image(offline_image, layout=spec["layout"]) if offline_image is not None else cap.grab()
            if cf is None:
                time.sleep(0.05)
                continue
            grabs += 1

            if spec["mode"] == "grid":
                t_i0 = time.perf_counter()
                model.predict(cf.full_bgr, classes=[0], imgsz=imgsz_arg, verbose=False)
                inf_ms.append((time.perf_counter() - t_i0) * 1000.0)
                inferences += 1
            else:
                for tkey, tile_bgr in cf.tiles.items():
                    vx, vy, vw, vh = cf.video_rects.get(tkey, (0, 0, tile_bgr.shape[1], tile_bgr.shape[0]))
                    crop = tile_bgr[vy : vy + vh, vx : vx + vw] if (vw > 0 and vh > 0) else tile_bgr
                    t_i0 = time.perf_counter()
                    model.predict(crop, classes=[0], imgsz=imgsz_arg, verbose=False)
                    inf_ms.append((time.perf_counter() - t_i0) * 1000.0)
                    inferences += 1

            cpu_samples.append(proc.cpu_percent(interval=None))
            ram_samples.append(proc.memory_info().rss / (1024 * 1024))
            if offline_image is not None and grabs >= 15:
                break

        wall = max(0.01, time.time() - t0)
        dec_elapsed = (link._decode_time_sec - dec_start) if link is not None else 0.0
        telemetry = link.device_telemetry() if link is not None else {"battery_pct": None, "temp_c": None}
    finally:
        if link is not None:
            link.disconnect()

    grabs_per_sec = round(grabs / wall, 2)
    num_tiles = 12 if spec["layout"] == "12up" else (4 if spec["layout"] == "4up" else 1)
    achieved_content_fps_per_cam = round((inferences / wall / num_tiles) * spec["speed"], 2) if spec["mode"] == "tile" else round(grabs_per_sec * spec["speed"], 2)

    return {
        "run": spec["run"],
        "name": spec["name"],
        "layout": spec["layout"],
        "mirror_width": spec["mirror_w"],
        "imgsz": list(spec["imgsz"]),
        "duration_sec": round(wall, 2),
        "grabs": grabs,
        "grabs_per_sec": grabs_per_sec,
        "decode_share_pct": round((dec_elapsed / wall) * 100.0, 2),
        "avg_inference_ms": round(sum(inf_ms) / max(1, len(inf_ms)), 2),
        "achieved_content_fps_per_cam": achieved_content_fps_per_cam,
        "pipeline_cpu_pct": round(sum(cpu_samples) / max(1, len(cpu_samples)), 1),
        "peak_ram_mb": round(max(ram_samples, default=0.0), 1),
        "tablet_battery_pct": telemetry.get("battery_pct"),
        "tablet_temp_c": telemetry.get("temp_c"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Godseye v4 Section 10 Four-Run Tablet Mirror Benchmark")
    parser.add_argument("--duration-sec", type=float, default=120.0, help="Seconds per benchmark run (use 1200 for full 20-min thermal test)")
    parser.add_argument("--offline-only", action="store_true", help="Run offline using synthetic/sample 1920x1088 frame")
    parser.add_argument("--image", default=None, help="Optional image for offline sweep")
    parser.add_argument("--model", default="yolov8n_int8_openvino_model")
    args = parser.parse_args()

    from ultralytics import YOLO
    model_path = args.model if os.path.exists(args.model) else ("yolov8n_openvino_model" if os.path.exists("yolov8n_openvino_model") else "yolov8n.pt")
    model = YOLO(model_path)

    offline_img = None
    if args.offline_only:
        if args.image and os.path.exists(args.image):
            offline_img = cv2.resize(cv2.imread(args.image), (1920, 1088))
        else:
            offline_img = np.zeros((1088, 1920, 3), dtype=np.uint8)

    rows = []
    for spec in FOUR_RUN_SPEC:
        print(f"Running Benchmark {spec['run']}: {spec['name']}...")
        rows.append(run_benchmark_case(spec, model, args.duration_sec, offline_image=offline_img))

    # Section 10 schedule decision
    r1 = rows[0]
    chosen_mirror = 1600 if r1["grabs_per_sec"] < 2.0 else 1920
    chosen_grid_w = 800 if r1["grabs_per_sec"] < 2.0 else 960

    os.makedirs("processed_data", exist_ok=True)
    report = {
        "timestamp": datetime.now().isoformat(),
        "model": model_path,
        "recommended_mirror_width": chosen_mirror,
        "recommended_grid_width": chosen_grid_w,
        "runs": rows,
    }
    with open("processed_data/benchmark_mirror.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    lines = [
        "# Godseye v4 Section 10 Four-Run Mirror Benchmark",
        f"- **Model:** `{model_path}`",
        f"- **Recommended Mirror Width:** `{chosen_mirror}` | **Grid Inference Width:** `{chosen_grid_w}`",
        "",
        "| Run | Layout | ImgSz | Grabs/s | Decode % | Inf (ms) | Content FPS/Cam | CPU % | Temp C |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['run']} | {r['layout']} | {r['imgsz'][0]}x{r['imgsz'][1]} | {r['grabs_per_sec']} | "
            f"{r['decode_share_pct']} | {r['avg_inference_ms']} | {r['achieved_content_fps_per_cam']} | "
            f"{r['pipeline_cpu_pct']} | {r['tablet_temp_c']} |"
        )
    with open("processed_data/benchmark_mirror.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("Saved processed_data/benchmark_mirror.json and processed_data/benchmark_mirror.md")


if __name__ == "__main__":
    main()
