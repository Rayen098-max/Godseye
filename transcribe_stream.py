"""
Stream verbatim audio transcription of the interaction.
"""
import os
import sys
import time
from dotenv import load_dotenv
from google import genai

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=API_KEY)
file_obj = client.files.get(name="files/3nai0sjh2u1p")
OUTPUT_FILE = "dialogue_transcript.md"

PROMPT = """
You are a forensic audio and speech-to-text expert.
Your goal is to transcribe every audible spoken dialogue between the customer and the sales consultant in this video (especially between [00:27] and [03:04]).

Please provide:

### 1. Audio Track & Acoustic Environment
- Clarity of speech, microphone distance (overhead camera mic), ambient sounds, background music/noise.
- Languages and dialects spoken (e.g. Hindi, English, Hinglish).

### 2. Chronological Verbatim Dialogue Transcript
For each audible statement or exchange:
- **[Timestamp]** (e.g. `[00:32]`)
- **Speaker:** (`Sales Executive` or `Customer`)
- **Spoken Words (Hindi / Hinglish):** Write the actual Hindi/Hinglish words spoken in Latin script.
- **English Translation:** Clear, accurate English translation.
- **Context / Action:** Brief note on what they are pointing at, holding, or doing at that exact second.

If certain words or phrases are partially muffled due to ceiling microphone distance or background store music, transcribe what can be deciphered and mark `[muffled]` or `[inaudible]` where necessary.

### 3. Summary of Spoken Agreements & Next Steps
What did the customer specifically inquire about, what prices or specifications were quoted, and what was the agreed conclusion when the customer walked out?
"""

models_to_try = ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-2.5-pro"]

for model_name in models_to_try:
    print(f"\n[STREAMING TRANSCRIPTION] Trying model: {model_name}...")
    try:
        t0 = time.time()
        response_stream = client.models.generate_content_stream(
            model=model_name,
            contents=[file_obj, PROMPT]
        )
        
        with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
            for chunk in response_stream:
                if chunk.text:
                    print(chunk.text, end="", flush=True)
                    f.write(chunk.text)
                    f.flush()
        
        print(f"\n\n[SUCCESS] Transcription completed with {model_name} in {time.time() - t0:.1f}s!")
        print(f"Transcript saved to: {OUTPUT_FILE}")
        sys.exit(0)
    except Exception as e:
        print(f"\nModel {model_name} failed: {e}")
        time.sleep(2)

print("All models failed.")
sys.exit(1)

