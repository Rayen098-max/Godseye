"""
Vision Agent: Sends video frames to Gemini 1.5 Flash and returns validated telemetry data.
"""
import os
import json
import logging
import time
import cv2
from google import genai
from google.genai import types
from schemas import IntersectionMetrics

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """
You are an expert Computer Vision Traffic Analytics Agent specializing in urban intersection telemetry, specifically monitoring the Shibuya Scramble Crossing in Tokyo.
Your objective is to examine each visual frame and extract precise, honest, objective metrics.

RULES:
1. Traffic Signals: Determine whether the primary vehicular light facing the crossing is RED, GREEN, or YELLOW. If hidden or during the all-walk scramble phase, mark RED.
2. Vehicle Counting: Count only clearly visible motorized vehicles (cars, taxis, buses, delivery trucks, motorcycles) within the intersection boundary.
3. Pedestrian Density: Differentiate between standard sidewalk queues (MODERATE/LOW) vs full scramble crossing green phase (SURGE_SCRAMBLE with hundreds crossing simultaneously).
4. Honesty & Objectivity: Never hallucinate numbers. If occluded by rain or lighting, provide your best bounded count and note it in brief_observation.
"""

USER_PROMPT = """
Analyze this real-time frame from the Shibuya intersection.
Extract:
- Current vehicular traffic light state
- Vehicle count inside or entering the intersection
- Pedestrian density level and estimated number of people actively crossing the zebra stripes
- Traffic flow status and visual condition notes
- Any safety incident or emergency vehicle presence
"""

class TrafficVisionAgent:
    def __init__(self, api_key: str = None, model: str = None):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY not found in environment or arguments.")
        
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        self.client = genai.Client(api_key=self.api_key)
        logger.info(f"TrafficVisionAgent initialized with model: {self.model}")

    def analyze_frame(self, frame_bgr) -> IntersectionMetrics:
        """
        Encodes a BGR OpenCV frame to JPEG, invokes Gemini with structured JSON schema,
        and returns a validated IntersectionMetrics object.
        """
        # Resize to standard 720p to optimize token bandwidth and latency
        h, w = frame_bgr.shape[:2]
        if w > 1280:
            frame_resized = cv2.resize(frame_bgr, (1280, int(h * 1280 / w)))
        else:
            frame_resized = frame_bgr

        # Encode to JPEG bytes
        success, buffer = cv2.imencode('.jpg', frame_resized, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not success:
            raise RuntimeError("Failed to encode frame to JPEG.")

        image_bytes = buffer.tobytes()

        # Call Gemini with structured output enforcement
        for attempt in range(3):
            try:
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=[
                        types.Part.from_bytes(data=image_bytes, mime_type='image/jpeg'),
                        USER_PROMPT
                    ],
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        response_mime_type="application/json",
                        response_schema=IntersectionMetrics,
                        temperature=0.1,  # Low temperature for deterministic factual reporting
                    )
                )
                
                raw_json = response.text
                data = json.loads(raw_json)
                return IntersectionMetrics(**data)

            except Exception as e:
                logger.warning(f"Gemini API attempt {attempt+1} failed: {e}")
                time.sleep(2 ** attempt)
        
        raise RuntimeError("Failed to process frame with Gemini Agent after 3 attempts.")
