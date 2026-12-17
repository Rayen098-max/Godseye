"""
Exports yolov8n.pt to OpenVINO FP32 (yolov8n_openvino_model) and optionally
quantizes to INT8 (yolov8n_int8_openvino_model) via NNCF calibrated on local store frames
(no external dataset downloads).
"""
import argparse
import glob
import os
import shutil
import cv2
import numpy as np


def _collect_calibration_tensors(calib_image: str, calib_dir: str, imgsz: int) -> list[np.ndarray]:
    frames = []
    if calib_dir and os.path.isdir(calib_dir):
        for p in sorted(glob.glob(os.path.join(calib_dir, "*.jpg")) + glob.glob(os.path.join(calib_dir, "*.png"))):
            img = cv2.imread(p)
            if img is not None:
                frames.append(img)

    if os.path.exists(calib_image):
        grid = cv2.imread(calib_image)
        if grid is not None:
            # Slice 2x2 quadrants (skipping 74px calibrator toolbar if 1280x794)
            if grid.shape[0] == 794 and grid.shape[1] == 1280:
                grid = grid[74:, :]
            h, w = grid.shape[:2]
            mh, mw = h // 2, w // 2
            frames.extend([
                grid[0:mh, 0:mw],
                grid[0:mh, mw:w],
                grid[mh:h, 0:mw],
                grid[mh:h, mw:w],
            ])

    if not frames:
        frames = [np.random.randint(0, 255, (360, 640, 3), dtype=np.uint8) for _ in range(4)]

    tensors = []
    for f in frames:
        resized = cv2.resize(f, (imgsz, imgsz))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        nchw = np.transpose(rgb, (2, 0, 1))[None, ...]
        tensors.append(nchw)
    return tensors


def export_int8_from_fp32(fp32_dir: str, int8_dir: str, tensors: list[np.ndarray]) -> None:
    import nncf
    import openvino as ov

    xml_files = glob.glob(os.path.join(fp32_dir, "*.xml"))
    if not xml_files:
        raise FileNotFoundError(f"No OpenVINO .xml found in {fp32_dir}")
    xml_path = xml_files[0]

    core = ov.Core()
    ov_model = core.read_model(xml_path)
    calib_dataset = nncf.Dataset(tensors)
    quantized_model = nncf.quantize(ov_model, calib_dataset, subset_size=len(tensors))

    if os.path.exists(int8_dir):
        shutil.rmtree(int8_dir)
    os.makedirs(int8_dir, exist_ok=True)
    out_xml = os.path.join(int8_dir, os.path.basename(xml_path))
    ov.save_model(quantized_model, out_xml)

    meta_src = os.path.join(fp32_dir, "metadata.yaml")
    if os.path.exists(meta_src):
        shutil.copy2(meta_src, os.path.join(int8_dir, "metadata.yaml"))
    print(f"OpenVINO INT8 quantized model saved to: {int8_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="yolov8n.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--int8", action="store_true", help="Quantize to INT8 using local store frames")
    parser.add_argument("--calib-image", default="processed_data/calibrator_studio_preview.jpg")
    parser.add_argument("--calib-dir", default="data/calib_frames")
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    print(f"Exporting {args.weights} to OpenVINO FP32 (imgsz={args.imgsz})...")
    out_fp32 = str(model.export(format="openvino", imgsz=args.imgsz, half=False))
    print(f"OpenVINO FP32 exported to: {out_fp32}")

    if args.int8:
        tensors = _collect_calibration_tensors(args.calib_image, args.calib_dir, args.imgsz)
        export_int8_from_fp32(out_fp32, "yolov8n_int8_openvino_model", tensors)


if __name__ == "__main__":
    main()
