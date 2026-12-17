"""
Quick Diagnostic Tool: Tests YouTube stream extraction and captures a test frame.
"""
import os
import cv2
from dotenv import load_dotenv
from stream_extractor import YouTubeLiveStream

load_dotenv()

STREAM_URL = os.getenv("STREAM_URL", "https://www.youtube.com/watch?v=Zhmmh7l6KEw")
OUTPUT_IMAGE = "sample_frame.jpg"

def main():
    print("=" * 60)
    print("TESTING YOUTUBE LIVE STREAM EXTRACTION")
    print(f"Target URL: {STREAM_URL}")
    print("=" * 60)

    stream = YouTubeLiveStream(STREAM_URL)
    try:
        print("[1/3] Resolving direct stream URL...")
        direct_url = stream.resolve_url()
        print(f"✓ Direct stream URL resolved (HLS protocol).")

        print("[2/3] Connecting OpenCV VideoCapture...")
        stream.open()
        print("✓ OpenCV connected to live stream.")

        print("[3/3] Reading live video frame...")
        ret, frame = stream.read_frame()
        if ret and frame is not None:
            h, w = frame.shape[:2]
            print(f"✓ Frame captured successfully! Resolution: {w}x{h}")
            cv2.imwrite(OUTPUT_IMAGE, frame)
            print(f"✓ Test frame saved to: {OUTPUT_IMAGE}")
            print("\nStream connectivity test PASSED! Ready for Gemini Vision Agent.")
        else:
            print("❌ Failed to read frame from video stream.")
    finally:
        stream.close()

if __name__ == "__main__":
    main()

