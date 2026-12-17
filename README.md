# 👁️ Godseye — AI Retail CCTV Store Auditing System

**Godseye** is a local-first, 4-camera retail CCTV auditing and customer-journey analytics pipeline built for **iVMS-4200** (`Camera_08`, `Camera_09`, `Camera_10`, `Camera_11`), combining **YOLOv8 + ByteTrack**, **Crowd-Analysis** trajectory/heatmap visualizations, **Local Ollama (`godseye-auditor`)**, and a **4-Key Gemini Rotation Pool** for near-zero cloud token usage.

---

## ✨ Key Capabilities

1. **Real-Time Drag-and-Drop Store Calibration (`store_calibrator.py`):**
   * Auto-focuses your paused **iVMS-4200** 4-camera grid.
   * Draw **[RED] Door** triggers, **[BLUE] Store Objects** (`Bedding`, `Chair & Desk`, `Massage Recliner`, `Sleep Lab`, `Foot Massager`, `Billing Counter`, `Touchscreen TV`, `Accessories`), and **[YELLOW] CRE Suit** signatures directly into your store's tab in `geometry_sheet.xlsx`.
2. **Door-Triggered Wake/Sleep & Per-Customer Bots (`godseye_pipeline.py`):**
   * **Operating Window:** 24-hour clock `11:00` to `21:00` (`--ignore-hours` for testing).
   * **Door-Triggered:** Sleeps (`IDLE DOOR WATCH`) when the store is empty; wakes all 4 cameras on door entry and spawns an individual **`CustomerBot`** thread per customer (`CUST-001`, `GRP-001`, etc.), even when 4–5 walk in together.
   * **CRE Recognition:** Identifies staff wearing **Blue Coat** or **Dark Blue T-shirt** (plus calibrated `CRE_SUIT` HSV profiles).
3. **Crowd-Analysis Live Showcase HUD & Visual Reports (`crowd_visualizer.py`):**
   * Live 2x2 HUD with **BLUE** (Objects), **YELLOW** (CRE), **GREEN** (Customers + walk trails), **RED** (Door), and **Cyan** interaction lines (`rect_distance`).
   * Generates `movement_tracks.png`, `stationary_heatmap.png`, and `store_timeline_graph.png` in `processed_data/`.
4. **3-Tab Excel Store Audit Workbook (`audit_workbook.py`):**
   * **Tab 1 (`Calculation_Rough_Sheet`):** Unbiased chronological log per Customer/Group/Zone.
   * **Tab 2 (`Parameters_Scorecard`):** 100-point SOP scorecard (19 weighted parameters + 3-min Non-Mall exception + Tab 1 evidence).
   * **Tab 3 (`Weekday_vs_Weekend_Insights`):** Live Excel formulas comparing Scenarios **S1–S4** across Weekday vs. Weekend.

---

## ⚡ Quick Start

1. **Configure Environment:** Copy `.env.example` to `.env` and add your Gemini API keys (4-key rotation supported) + Ollama config.
2. **Create Local Ollama Auditor Model:**
   ```powershell
   ollama create godseye-auditor -f Modelfile.godseye
   ```
3. **Install Dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```
4. **Calibrate Store Layout (Pause iVMS-4200 4-Camera View):**
   ```powershell
   python store_calibrator.py --store Andheri_Lux
   ```
5. **Run Godseye Live Showcase & Audit:**
   ```powershell
   python godseye_pipeline.py --store Andheri_Lux
   ```
