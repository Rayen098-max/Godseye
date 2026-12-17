"""
Universal Free Vision Provider:
Routes image processing and stream analysis through 100% free multimodal LLM providers.
Supports:
1. Google AI Studio (Gemini 3.5 Flash-Lite / 3.8 Flash) - 1,500 free requests/day
2. OpenRouter Free Tier (Llama 3.2 11B Vision Free, Qwen 2 VL Free, Gemini Flash Free)
3. Groq Cloud Free Tier (Llama 3.2 11B/90B Vision Preview) - 30 free requests/min
4. GitHub Models Free Tier (GPT-4o-mini / Phi-3.5-vision)
"""
import os
import json
import base64
import logging
import cv2
from dotenv import load_dotenv
from pydantic import BaseModel
from schemas import IntersectionMetrics

load_dotenv()
logger = logging.getLogger("FreeVision")

PROMPT = """Analyze this traffic intersection frame.
Return a valid JSON object matching the schema:
- traffic_light_state: ("RED", "GREEN", "YELLOW", or "UNKNOWN")
- vehicle_count: integer
- pedestrian_density: ("EMPTY", "LOW", "MODERATE", "HEAVY", or "SURGE_SCRAMBLE")
- estimated_pedestrians_crossing: integer
- traffic_flow_status: ("CLEAR", "FLOWING", "SLOW_CONGESTION", or "GRIDLOCK")
- weather_or_lighting: string
- anomaly_or_incident: boolean
- brief_observation: string (one concise sentence)
"""

def encode_image_to_base64(image_path_or_frame):
    """Encodes an OpenCV BGR frame or an image file path to a base64 data URI."""
    if isinstance(image_path_or_frame, str):
        with open(image_path_or_frame, "rb") as f:
            b64_data = base64.b64encode(f.read()).decode("utf-8")
            return f"data:image/jpeg;base64,{b64_data}"
    else:
        # Resize if width > 1280 to save token usage
        h, w = image_path_or_frame.shape[:2]
        if w > 1280:
            frame_resized = cv2.resize(image_path_or_frame, (1280, int(h * 1280 / w)))
        else:
            frame_resized = image_path_or_frame
        _, buffer = cv2.imencode(".jpg", frame_resized, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        b64_data = base64.b64encode(buffer.tobytes()).decode("utf-8")
        return f"data:image/jpeg;base64,{b64_data}"

class FreeVisionEngine:
    def __init__(self, provider: str = None):
        self.provider = provider or os.getenv("FREE_VISION_PROVIDER", "gemini").lower()
        logger.info(f"Initialized FreeVisionEngine with primary provider: {self.provider}")

    def analyze_with_gemini(self, frame_or_path) -> IntersectionMetrics:
        """Uses Google AI Studio free tier tokens."""
        from google import genai
        from google.genai import types

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set.")

        client = genai.Client(api_key=api_key)
        model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

        if isinstance(frame_or_path, str):
            with open(frame_or_path, "rb") as f:
                img_bytes = f.read()
        else:
            h, w = frame_or_path.shape[:2]
            frame_resized = cv2.resize(frame_or_path, (1280, int(h * 1280 / w))) if w > 1280 else frame_or_path
            _, buf = cv2.imencode(".jpg", frame_resized, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            img_bytes = buf.tobytes()

        response = client.models.generate_content(
            model=model,
            contents=[
                types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
                PROMPT
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=IntersectionMetrics,
                temperature=0.1
            )
        )
        return IntersectionMetrics(**json.loads(response.text))

    def analyze_with_openai_compatible(self, frame_or_path, base_url: str, api_key: str, model: str) -> IntersectionMetrics:
        """Generic OpenAI-compatible caller for OpenRouter, Groq, or FreeLLMAPI gateways."""
        from openai import OpenAI

        client = OpenAI(base_url=base_url, api_key=api_key)
        data_uri = encode_image_to_base64(frame_or_path)

        response = client.chat.completions.create(
            model=model,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": PROMPT},
                        {"type": "image_url", "image_url": {"url": data_uri}}
                    ]
                }
            ],
            temperature=0.1
        )
        raw_json = response.choices[0].message.content
        return IntersectionMetrics(**json.loads(raw_json))

    def analyze_with_openrouter_free(self, frame_or_path) -> IntersectionMetrics:
        """Uses OpenRouter's 100% free vision tier."""
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY is not set.")
        model = os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.2-11b-vision-instruct:free")
        return self.analyze_with_openai_compatible(
            frame_or_path,
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
            model=model
        )

    def analyze_with_groq_free(self, frame_or_path) -> IntersectionMetrics:
        """Uses Groq Cloud's ultra-fast free vision tier."""
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY is not set.")
        model = os.getenv("GROQ_MODEL", "llama-3.2-11b-vision-preview")
        return self.analyze_with_openai_compatible(
            frame_or_path,
            base_url="https://api.groq.com/openai/v1",
            api_key=api_key,
            model=model
        )

    def analyze(self, frame_or_path) -> IntersectionMetrics:
        """Dispatches to the configured free provider with automatic fallback."""
        providers = [self.provider]
        # Automatic fallback order
        for fallback in ["gemini", "openrouter", "groq"]:
            if fallback not in providers:
                providers.append(fallback)

        last_error = None
        for p in providers:
            try:
                if p == "gemini":
                    return self.analyze_with_gemini(frame_or_path)
                elif p == "openrouter":
                    return self.analyze_with_openrouter_free(frame_or_path)
                elif p == "groq":
                    return self.analyze_with_groq_free(frame_or_path)
            except Exception as e:
                logger.warning(f"Free provider '{p}' failed: {e}. Trying next...")
                last_error = e

        raise RuntimeError(f"All free vision providers failed. Last error: {last_error}")

