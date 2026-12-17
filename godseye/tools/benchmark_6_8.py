"""
Section 6.8 Hardware & OpenVINO Benchmark:
Measures real i3-1315U performance BEFORE scheduling parameters are locked:
  - PyTorch FP32 vs OpenVINO FP32 vs OpenVINO INT8 inference latency (480px & 640px)
  - Live iVMS-4200 capture: 10 min 1-camera at 8x, then 10 min 4-cameras at 2x
  - Records grabs/sec, ms/inference, pipeline CPU %, iVMS CPU %, RAM MB, dropped frames
  - Outputs processed_data/benchmark_6_8.json and processed_data/benchmark_6_8.md
"""
import argparse
import json
import os
import time
from datetime import datetime
from typing import Any, Dict, List, Optional
import cv2
import numpy as np
import psutil

from godseye.core.capture import CaptureManager


def _ivms_cpu_percent(procs: List[psutil.Process]) -> float:
    total = 0.0
    for p in procs:
        try:
            total += p.cpu_percent(interval=None)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return total


def _find_ivms_processes() -> List[psutil.Process]:
    found = []
    for p in psutil.process_iter(["name"]):
        try:
            name = (p.info.get("name") or "").lower()
            if "ivms" in name:
                p.cpu_percent(interval=None)
                found.append(p)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return found


def benchmark_model_variants(sample_frame_bgr: np.ndarray, iters: int = 30) -> Dict[str, Any]:
    from ultralytics import YOLO

    results: Dict[str, Any] = {}
    candidates = [("pytorch_fp32", "yolov8n.pt")]
    if os.path.exists("yolov8n_openvino_model"):
        candidates.append(("openvino_fp32_or_int8", "yolov8n_openvino_model"))
    if os.path.exists("yolov8n_int8_openvino_model"):
        candidates.append(("openvino_int8", "yolov8n_int8_openvino_model"))

    for label, path in candidates:
        if not os.path.exists(path):
            continue
        model = YOLO(path)
        for imgsz in (480, 640):
            # Warmup
            for _ in range(3):
                model.predict(sample_frame_bgr, classes=[0], imgsz=imgsz, verbose=False)
            times_ms = []
            for _ in range(iters):
                t0 = time.perf_counter()
                model.predict(sample_frame_bgr, classes=[0], imgsz=imgsz, verbose=False)
                times_ms.append((time.perf_counter() - t0) * 1000.0)
            avg_ms = sum(times_ms) / len(times_ms)
            p95_ms = sorted(times_ms)[int(0.95 * (len(times_ms) - 1))]
            results[f"{label}_{imgsz}"] = {
                "model_path": path,
                "imgsz": imgsz,
                "avg_ms": round(avg_ms, 2),
                "p95_ms": round(p95_ms, 2),
                "max_det_per_sec": round(1000.0 / max(0.1, avg_ms), 2),
            }
    return results


def benchmark_live_pass(
    duration_sec: float,
    cameras: int,
    label: str,
    model_path: str,
    imgsz: int,
    target_fps_per_cam: float,
    auto_resume_paused: bool = True,
) -> Dict[str, Any]:
    from ultralytics import YOLO
    from godseye.core.config import load_bot_config_raw

    cap = CaptureManager(check_foreground=True)
    rect = cap.focus_and_rect()
    print(f"  Focused iVMS rect: {rect}")
    bilbo_cfg = load_bot_config_raw("bilbo")
    play_xy = bilbo_cfg.get("ui_controls", {}).get("play_pause_xy")

    model = YOLO(model_path)
    this_proc = psutil.Process(os.getpid())
    this_proc.cpu_percent(interval=None)
    ivms_procs = _find_ivms_processes()

    cam_names = cap.CAMERAS[:cameras]
    grabs = 0
    inferences = 0
    dropped = 0
    frozen_grabs = 0
    auto_resumes = 0
    inf_ms_list: List[float] = []
    pipe_cpu_samples: List[float] = []
    ivms_cpu_samples: List[float] = []
    ram_samples: List[float] = []

    t_start = time.time()
    last_print = t_start
    last_change_t = t_start
    last_resume_t = 0.0
    prev_hash = None
    interval = 1.0 / max(0.2, target_fps_per_cam * cameras)

    while (time.time() - t_start) < duration_sec:
        loop_t0 = time.time()
        cf = cap.grab()
        grabs += 1
        if prev_hash == cf.grid_hash:
            frozen_grabs += 1
            if (
                auto_resume_paused
                and play_xy
                and cf.foreground_ok
                and (loop_t0 - last_change_t) > 3.0
                and (loop_t0 - last_resume_t) > 6.0
            ):
                import pyautogui
                pyautogui.click(int(play_xy[0]), int(play_xy[1]))
                auto_resumes += 1
                last_resume_t = loop_t0
                print(f"  [{label}] Playback paused/frozen >3s -> clicked Play/Pause at {play_xy}")
        else:
            last_change_t = loop_t0
        prev_hash = cf.grid_hash

        for cam in cam_names:
            t_inf0 = time.perf_counter()
            model.predict(cf.quads[cam], classes=[0], imgsz=imgsz, verbose=False)
            inf_ms_list.append((time.perf_counter() - t_inf0) * 1000.0)
            inferences += 1

        pipe_cpu_samples.append(this_proc.cpu_percent(interval=None))
        ivms_cpu_samples.append(_ivms_cpu_percent(ivms_procs))
        ram_samples.append(this_proc.memory_info().rss / (1024 * 1024))

        now_t = time.time()
        if (now_t - last_print) >= 10.0:
            avg_so_far = sum(inf_ms_list) / max(1, len(inf_ms_list))
            print(
                f"  [{label}] {now_t - t_start:.0f}/{duration_sec:.0f}s | grabs={grabs} "
                f"frozen={frozen_grabs} avg_inf={avg_so_far:.1f}ms fg={cf.foreground_ok}"
            )
            last_print = now_t

        elapsed_loop = time.time() - loop_t0
        if elapsed_loop > interval * 1.5:
            dropped += 1
        else:
            time.sleep(max(0.0, interval - elapsed_loop))

    total_wall = max(0.1, time.time() - t_start)
    avg_inf = sum(inf_ms_list) / max(1, len(inf_ms_list))
    return {
        "pass": label,
        "duration_sec": round(total_wall, 1),
        "cameras": cameras,
        "imgsz": imgsz,
        "grabs": grabs,
        "grabs_per_sec": round(grabs / total_wall, 2),
        "inferences": inferences,
        "avg_inference_ms": round(avg_inf, 2),
        "pipeline_cpu_pct_avg": round(sum(pipe_cpu_samples) / max(1, len(pipe_cpu_samples)), 1),
        "ivms_cpu_pct_avg": round(sum(ivms_cpu_samples) / max(1, len(ivms_cpu_samples)), 1),
        "ram_mb_peak": round(max(ram_samples, default=0.0), 1),
        "dropped_frames": dropped,
        "frozen_grabs": frozen_grabs,
        "auto_resumes": auto_resumes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Godseye Section 6.8 Hardware & OpenVINO Benchmark")
    parser.add_argument("--duration-sec", type=float, default=600.0, help="Seconds per live pass (default 600 = 10 min)")
    parser.add_argument("--offline-only", action="store_true", help="Benchmark model inference on saved store frame without iVMS live capture")
    parser.add_argument("--image", default="processed_data/calibrator_studio_preview.jpg", help="Sample frame for offline sweep")
    args = parser.parse_args()

    os.makedirs("processed_data", exist_ok=True)
    img = cv2.imread(args.image) if os.path.exists(args.image) else np.zeros((360, 640, 3), dtype=np.uint8)
    quad = img[74:434, 0:640] if img.shape[0] >= 434 and img.shape[1] >= 640 else cv2.resize(img, (640, 360))

    print("Running model inference comparison (480px & 640px)...")
    model_results = benchmark_model_variants(quad, iters=25)

    live_passes = []
    if not args.offline_only:
        best_model = "yolov8n_int8_openvino_model" if os.path.exists("yolov8n_int8_openvino_model") else (
            "yolov8n_openvino_model" if os.path.exists("yolov8n_openvino_model") else "yolov8n.pt"
        )
        print(f"Pass A ({args.duration_sec}s): 1 camera at 8x using {best_model} @ 480px...")
        live_passes.append(benchmark_live_pass(args.duration_sec, 1, "1cam_8x_triage", best_model, 480, 3.0))
        print(f"Pass B ({args.duration_sec}s): 4 cameras at 2x using {best_model} @ 640px...")
        live_passes.append(benchmark_live_pass(args.duration_sec, 4, "4cam_2x_tracked", best_model, 640, 1.5))

    # Determine Section 6.8 recommendation (>60ms threshold -> 1 camera sequential)
    ov_640 = model_results.get("openvino_int8_640") or model_results.get("openvino_fp32_or_int8_640") or model_results.get("pytorch_fp32_640")
    single_cam_only = bool(ov_640 and ov_640["avg_ms"] > 60.0)

    report = {
        "timestamp": datetime.now().isoformat(),
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "model_variants": model_results,
        "live_passes": live_passes,
        "recommend_single_camera_tracked_pass": single_cam_only,
    }

    with open("processed_data/benchmark_6_8.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    lines = [
        "# Godseye Section 6.8 Hardware Benchmark Report",
        f"- **Timestamp:** {report['timestamp']}",
        f"- **CPU logical threads:** {report['cpu_count_logical']} | **RAM:** {report['ram_total_gb']} GB",
        f"- **Single-camera tracked pass required (>60ms):** {single_cam_only}",
        "",
        "## Model Inference Comparison",
        "| Variant | ImgSz | Avg ms | P95 ms | Max Det/sec |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, m in model_results.items():
        lines.append(f"| {name} | {m['imgsz']} | {m['avg_ms']} | {m['p95_ms']} | {m['max_det_per_sec']} |")

    if live_passes:
        lines.extend([
            "",
            "## Live iVMS-4200 Passes",
            "| Pass | Duration (s) | Cams | ImgSz | Grabs/s | Avg Inf (ms) | Pipe CPU % | iVMS CPU % | Peak RAM (MB) | Dropped |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for p in live_passes:
            lines.append(
                f"| {p['pass']} | {p['duration_sec']} | {p['cameras']} | {p['imgsz']} | "
                f"{p['grabs_per_sec']} | {p['avg_inference_ms']} | {p['pipeline_cpu_pct_avg']} | "
                f"{p['ivms_cpu_pct_avg']} | {p['ram_mb_peak']} | {p['dropped_frames']} |"
            )

    with open("processed_data/benchmark_6_8.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("Saved processed_data/benchmark_6_8.json and processed_data/benchmark_6_8.md")


if __name__ == "__main__":
    main()
