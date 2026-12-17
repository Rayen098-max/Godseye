"""
Stream forensic multimodal analysis directly from the active uploaded video file.
"""
import os
import sys
import time
from dotenv import load_dotenv
from google import genai

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
FILE_NAME = "files/3nai0sjh2u1p"
OUTPUT_FILE = "shop_video_analysis_report.md"

client = genai.Client(api_key=API_KEY)

print(f"Retrieving active file: {FILE_NAME}...")
video_file = client.files.get(name=FILE_NAME)
print(f"File verified. State: {video_file.state.name}, MIME: {video_file.mime_type}")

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

models_to_try = ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-2.5-pro"]

for model_name in models_to_try:
    print(f"\nAttempting analysis with model: {model_name}...")
    try:
        t0 = time.time()
        response_stream = client.models.generate_content_stream(
            model=model_name,
            contents=[video_file, PROMPT]
        )
        
        full_text = []
        with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
            for chunk in response_stream:
                if chunk.text:
                    print(chunk.text, end="", flush=True)
                    f.write(chunk.text)
                    f.flush()
                    full_text.append(chunk.text)
        
        print(f"\n\n[SUCCESS] Analysis completed with {model_name} in {time.time() - t0:.1f}s!")
        print(f"Report saved to: {OUTPUT_FILE}")
        sys.exit(0)
    except Exception as e:
        print(f"Failed with {model_name}: {e}")

print("All models failed.")
sys.exit(1)

