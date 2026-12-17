"""
Storage Manager: Logs real-time metrics to SQLite and CSV.
"""
import os
import sqlite3
import pandas as pd
from datetime import datetime
from schemas import IntersectionMetrics

class MetricsLogger:
    def __init__(self, db_path: str = "traffic_metrics.db", csv_path: str = "traffic_metrics.csv"):
        self.db_path = db_path
        self.csv_path = csv_path
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    traffic_light_state TEXT,
                    vehicle_count INTEGER,
                    pedestrian_density TEXT,
                    estimated_pedestrians_crossing INTEGER,
                    traffic_flow_status TEXT,
                    weather_or_lighting TEXT,
                    anomaly_or_incident BOOLEAN,
                    brief_observation TEXT
                )
            """)
            conn.commit()

    def log(self, metrics: IntersectionMetrics):
        ts = datetime.utcnow().isoformat()
        row_dict = metrics.model_dump()
        row_dict["timestamp"] = ts

        # 1. SQLite insert
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO metrics (
                    timestamp, traffic_light_state, vehicle_count,
                    pedestrian_density, estimated_pedestrians_crossing,
                    traffic_flow_status, weather_or_lighting,
                    anomaly_or_incident, brief_observation
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                ts,
                metrics.traffic_light_state,
                metrics.vehicle_count,
                metrics.pedestrian_density,
                metrics.estimated_pedestrians_crossing,
                metrics.traffic_flow_status,
                metrics.weather_or_lighting,
                metrics.anomaly_or_incident,
                metrics.brief_observation
            ))
            conn.commit()

        # 2. Append to CSV
        df = pd.DataFrame([row_dict])
        header = not os.path.exists(self.csv_path)
        df.to_csv(self.csv_path, mode='a', header=header, index=False)
