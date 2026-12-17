"""
Comprehensive Multimodal Video & Audio Analysis using Gemini File API.
"""
import os
import sys
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
VIDEO_PATH = r"C:\Users\Rayen Pereira\Downloads\WhatsApp Video 2026-11-12 at 5.51.56 PM.mp4"
MODEL = "gemini-3.8-flash"  # Supports high-context video + audio

if not API_KEY:
    print("ERROR: GEMINI_API_KEY is not set.")
    sys.exit(1)

client = genai.Client(api_key=API_KEY)

print(f"Uploading video: {VIDEO_PATH} (~{os.path.getsize(VIDEO_PATH) / 1024 / 1024:.2f} MB)...")
t0 = time.time()
video_file = client.files.upload(file=VIDEO_PATH)
print(f"Upload complete in {time.time() - t0:.1f}s. File URI: {video_file.uri}")

print("Waiting for video processing to complete on Google's servers...")
while video_file.state.name == "PROCESSING":
    print(".", end="", flush=True)
    time.sleep(3)
    video_file = client.files.get(name=video_file.name)

print(f"\nVideo state: {video_file.state.name}")
if video_file.state.name == "FAILED":
    print("ERROR: Video processing failed on Google servers.")
    sys.exit(1)

PROMPT = """
You are an expert multimodal forensic video and audio analyst.
Analyze this entire 5-minute video and its accompanying audio track thoroughly and in exhaustive detail.

Provide a comprehensive report structured into the following sections:

1. EXECUTIVE SUMMARY
A concise overview of what this video depicts, the setting, and the primary activity taking place.

2. SHOP SETTING, LAYOUT & INVENTORY
- What kind of shop / establishment is this?
- Layout description (counters, entrances, shelves, displays, registers, equipment, furniture).
- Detailed inventory / products visible (items on shelves, brands, packages, types of goods, decorations, signage).

3. PEOPLE PRESENT (PERSON PROFILES)
For each person who appears or is heard:
- Identifier (e.g. Person 1 [Shopkeeper/Cashier], Person 2 [Customer in Blue Shirt], etc.)
- Physical appearance, estimated age, clothing, accessories.
- Role and behavior throughout the video.
- Timestamps when they enter, stay, and exit.

4. DETAILED CHRONOLOGICAL EVENT TIMELINE
A timestamped breakdown (e.g. [00:00 - 00:45], [00:45 - 01:30], etc.) describing:
- Exactly what is happening second by second or phase by phase.
- Hand movements, transactions, items picked up, inspected, exchanged, or purchased.
- Any notable gestures, reactions, or interactions between people.

5. AUDIO & DIALOGUE TRANSCRIPTION / ANALYSIS
- Ambient sounds, background noise, TV/radio, vehicle noise, street noise, or notifications.
- Languages or dialects spoken.
- Verbatim or near-verbatim transcription/translation of all audible conversations, statements, and exchanges between individuals with speaker labels and timestamps.
- Tone, mood, and volume of speech (e.g. casual, hurried, tense, friendly).

6. KEY OBSERVATIONS & NOTABLE DETAILS
- Any money or payment exchanges (cash, card, QR code, phone).
- Any unusual, suspicious, or notable behavior, anomalies, or security-relevant events.
- Concluding summary of the entire event.
"""

print(f"Sending prompt to {MODEL}...")
t1 = time.time()
try:
    response = client.models.generate_content(
        model=MODEL,
        contents=[video_file, PROMPT],
    )
    analysis_text = response.text
    print(f"\nAnalysis complete in {time.time() - t1:.1f}s!\n")
    
    output_report_path = "shop_video_analysis_report.md"
    with open(output_report_path, "w", encoding="utf-8") as f:
        f.write(analysis_text)
    print(f"Report saved to: {output_report_path}")
    print("\n" + "="*70)
    print(analysis_text)
    print("="*70)

except Exception as e:
    print(f"Error during model generation: {e}")
    # Fallback to gemini-2.5-pro or gemini-3.5-flash if needed
    try:
        print("Retrying with gemini-2.5-pro...")
        response = client.models.generate_content(
            model="gemini-2.5-pro",
            contents=[video_file, PROMPT],
        )
        analysis_text = response.text
        output_report_path = "shop_video_analysis_report.md"
        with open(output_report_path, "w", encoding="utf-8") as f:
            f.write(analysis_text)
        print(f"Report saved to: {output_report_path}")
        print("\n" + "="*70)
        print(analysis_text)
        print("="*70)
    except Exception as e2:
        print(f"Fallback error: {e2}")

