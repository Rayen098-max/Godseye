"""
Main Orchestrator: Runs the Live YouTube -> OpenCV -> Gemini 1.5 Flash Vision Pipeline.
"""
import os
import sys
import time
import signal
import logging
from dotenv import load_dotenv

from stream_extractor import YouTubeLiveStream
from database import MetricsLogger
from free_vision_provider import FreeVisionEngine

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("TrafficMonitor")

# Configuration from environment
STREAM_URL = os.getenv("STREAM_URL", "https://www.youtube.com/watch?v=Zhmmh7l6KEw")
SAMPLE_INTERVAL = float(os.getenv("SAMPLE_INTERVAL_SECONDS", "3.0"))
CSV_PATH = os.getenv("CSV_OUTPUT_PATH", "traffic_metrics.csv")
DB_PATH = os.getenv("DB_OUTPUT_PATH", "traffic_metrics.db")
API_KEY = os.getenv("GEMINI_API_KEY")
SHOW_PREVIEW = os.getenv("SHOW_PREVIEW", "false").lower() in ("true", "1", "yes") or "--preview" in sys.argv

class TrafficMonitorApp:
    def __init__(self):
        self.running = True
        self.stream = YouTubeLiveStream(STREAM_URL)
        self.engine = FreeVisionEngine()
        self.logger_db = MetricsLogger(db_path=DB_PATH, csv_path=CSV_PATH)
        
        # Telemetry aggregators
        self.total_frames = 0
        self.signal_transitions = 0
        self.last_signal = None
        self.total_vehicles_observed = 0

    def handle_shutdown(self, signum, frame):
        logger.info("\nReceived stop signal. Shutting down gracefully...")
        self.running = False

    def run(self):
        signal.signal(signal.SIGINT, self.handle_shutdown)
        signal.signal(signal.SIGTERM, self.handle_shutdown)

        logger.info("=" * 65)
        logger.info("SHIBUYA SCRAMBLE CROSSING - REAL-TIME AI VISION AGENT")
        logger.info(f"Target Stream: {STREAM_URL}")
        logger.info(f"Sampling Interval: Every {SAMPLE_INTERVAL}s")
        logger.info("=" * 65)

        self.stream.open()
        start_time = time.time()

        try:
            while self.running:
                loop_start = time.time()

                ret, frame = self.stream.read_frame()
                if not ret or frame is None:
                    logger.warning("Empty frame received. Retrying...")
                    time.sleep(1)
                    continue

                # Process frame with Free Vision Provider Engine
                try:
                    metrics = self.engine.analyze(frame)
                    self.logger_db.log(metrics)

                    # Update counters
                    self.total_frames += 1
                    self.total_vehicles_observed += metrics.vehicle_count
                    if self.last_signal and metrics.traffic_light_state != self.last_signal:
                        self.signal_transitions += 1
                    self.last_signal = metrics.traffic_light_state

                    # Display clean live telemetry card
                    signal_color_map = {
                        "RED": "🔴 RED",
                        "GREEN": "🟢 GREEN",
                        "YELLOW": "🟡 YELLOW",
                        "UNKNOWN": "⚪ UNKNOWN"
                    }
                    display_signal = signal_color_map.get(metrics.traffic_light_state, metrics.traffic_light_state)

                    print("\n" + "─" * 60)
                    print(f"⏱️ [{time.strftime('%H:%M:%S')}] Frame #{self.total_frames} | Signal: {display_signal} | Flow: {metrics.traffic_flow_status}")
                    print(f"🚗 Vehicles in Box: {metrics.vehicle_count} | 🚶 Pedestrians: {metrics.pedestrian_density} (~{metrics.estimated_pedestrians_crossing} crossing)")
                    print(f"💡 Observation: {metrics.brief_observation}")
                    if metrics.anomaly_or_incident:
                        print("⚠️ ALERT: Incident/Emergency detected!")
                    print("─" * 60)

                    # Optional visual HUD preview window
                    if SHOW_PREVIEW:
                        import cv2
                        display_frame = frame.copy()
                        hud_text = f"Signal: {metrics.traffic_light_state} | Vehicles: {metrics.vehicle_count} | Crowd: {metrics.pedestrian_density}"
                        cv2.rectangle(display_frame, (10, 10), (750, 60), (0, 0, 0), -1)
                        cv2.putText(display_frame, hud_text, (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
                        cv2.imshow("Shibuya Scramble Crossing - AI Live Telemetry", display_frame)
                        if cv2.waitKey(1) & 0xFF == ord('q'):
                            logger.info("Quit key pressed. Exiting...")
                            break

                except Exception as e:
                    logger.error(f"Error analyzing frame: {e}")

                # Maintain sample interval
                elapsed = time.time() - loop_start
                sleep_time = max(0.1, SAMPLE_INTERVAL - elapsed)
                time.sleep(sleep_time)

        except KeyboardInterrupt:
            logger.info("\nCtrl+C detected. Shutting down gracefully...")

        finally:
            self.stream.close()
            if SHOW_PREVIEW:
                import cv2
                cv2.destroyAllWindows()
            total_duration = time.time() - start_time
            print("\n" + "=" * 65)
            print("MONITORING SESSION SUMMARY")
            print(f"Total Duration: {total_duration/60:.2f} minutes")
            print(f"Total Frames Analyzed: {self.total_frames}")
            print(f"Signal Transitions Logged: {self.signal_transitions}")
            print(f"Average Vehicles / Frame: {self.total_vehicles_observed / max(1, self.total_frames):.1f}")
            print(f"Data saved to: {CSV_PATH} and {DB_PATH}")
            print("=" * 65)

if __name__ == "__main__":
    if not API_KEY or API_KEY == "YOUR_GEMINI_API_KEY_HERE":
        print("\n❌ ERROR: Please set your GEMINI_API_KEY in .env file or environment variables.")
        print("Get your free key from: https://aistudio.google.com\n")
        sys.exit(1)

    app = TrafficMonitorApp()
    app.run()
