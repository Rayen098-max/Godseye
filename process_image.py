"""
Process any single image using 100% free multimodal LLM tokens.
Usage:
    python process_image.py <image_path>
Example:
    python process_image.py sample_frame.jpg
"""
import sys
import os
from free_vision_provider import FreeVisionEngine

def main():
    if len(sys.argv) < 2:
        image_path = "sample_frame.jpg"
        print(f"No image path specified. Defaulting to: {image_path}")
    else:
        image_path = sys.argv[1]

    if not os.path.exists(image_path):
        print(f"ERROR: File not found: {image_path}")
        sys.exit(1)

    print("=" * 60)
    print("PROCESSING IMAGE WITH FREE VISION TOKENS")
    print(f"Image: {image_path}")
    print("=" * 60)

    engine = FreeVisionEngine()
    try:
        metrics = engine.analyze(image_path)
        print("\n✓ Analysis Successful!\n")
        print(f"🚦 Traffic Light: {metrics.traffic_light_state}")
        print(f"🚗 Vehicles Detected: {metrics.vehicle_count}")
        print(f"🚶 Pedestrian Crowd: {metrics.pedestrian_density} (~{metrics.estimated_pedestrians_crossing} crossing)")
        print(f"🛣️ Traffic Flow: {metrics.traffic_flow_status}")
        print(f"🌤️ Lighting/Weather: {metrics.weather_or_lighting}")
        print(f"💡 AI Observation: {metrics.brief_observation}")
        if metrics.anomaly_or_incident:
            print("⚠️ ALERT: Incident or anomaly flagged!")
        
        print("\nFull JSON Response:")
        print(metrics.model_dump_json(indent=2))

    except Exception as e:
        print(f"\n❌ Error processing image: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()

