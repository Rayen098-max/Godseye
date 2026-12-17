"""
Hybrid Auditor Engine:
1. Primary ($0 Token): Local Ollama ('audi-auditor:latest' based on qwen2.5vl:3b).
2. Secondary (4-Key Rotation Pool): Google Gemini API keys rotated round-robin
   with automatic cooldown on 429/503 errors, used ONLY for low-confidence
   high-weight tie-breakers or when Ollama is unavailable.
"""
import os
import json
import time
import base64
import logging
import requests
import cv2
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger("HybridAuditor")


class GeminiKeyRotator:
    """Thread-safe round-robin 4-key rotator with automatic cooldown on quota errors."""

    def __init__(self, keys: Optional[List[str]] = None, model: Optional[str] = None):
        raw_keys = keys or os.getenv("GEMINI_API_KEYS", os.getenv("GEMINI_API_KEY", ""))
        if isinstance(raw_keys, str):
            self.keys = [k.strip() for k in raw_keys.split(",") if k.strip()]
        else:
            self.keys = list(raw_keys)

        self.model = model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        self.index = 0
        self.cooldown_until: Dict[str, float] = {k: 0.0 for k in self.keys}
        self.usage_counts: Dict[str, int] = {k: 0 for k in self.keys}
        logger.info(f"GeminiKeyRotator initialized with {len(self.keys)} API key(s).")

    def get_next_key(self) -> Optional[str]:
        if not self.keys:
            return None
        now = time.time()
        for _ in range(len(self.keys)):
            key = self.keys[self.index]
            self.index = (self.index + 1) % len(self.keys)
            if now >= self.cooldown_until.get(key, 0.0):
                return key
        return None

    def mark_rate_limited(self, key: str, cooldown_seconds: int = 65):
        self.cooldown_until[key] = time.time() + cooldown_seconds
        logger.warning(f"Key ...{key[-6:]} rate-limited. Cooling down for {cooldown_seconds}s.")

    def call_gemini(self, prompt: str, image_bgr=None) -> str:
        from google import genai
        from google.genai import types

        last_err = None
        for _ in range(len(self.keys)):
            key = self.get_next_key()
            if not key:
                raise RuntimeError("All 4 Gemini API keys are currently in cooldown.")
            try:
                client = genai.Client(api_key=key)
                contents: List[Any] = []
                if image_bgr is not None:
                    ok, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                    if ok:
                        contents.append(types.Part.from_bytes(data=buf.tobytes(), mime_type="image/jpeg"))
                contents.append(prompt)

                res = client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=types.GenerateContentConfig(temperature=0.1),
                )
                self.usage_counts[key] += 1
                return res.text
            except Exception as e:
                err_str = str(e)
                last_err = e
                if "429" in err_str or "503" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                    self.mark_rate_limited(key)
                else:
                    logger.warning(f"Gemini call failed on key ...{key[-6:]}: {e}")
        raise RuntimeError(f"All Gemini keys failed. Last error: {last_err}")

    def get_usage_summary(self) -> Dict[str, int]:
        return {f"...{k[-6:]}": count for k, count in self.usage_counts.items()}


class HybridAuditor:
    """Runs 95%+ of vision & scoring locally on Ollama ('audi-auditor'), using Gemini only as tie-breaker."""

    def __init__(self, sops_path: str = "audit_sops.json", max_cloud_calls_per_session: int = 120):
        self.ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        self.ollama_model = os.getenv("OLLAMA_MODEL", "godseye-auditor:latest")
        self.rotator = GeminiKeyRotator()
        self.max_cloud_calls = max_cloud_calls_per_session
        self.cloud_calls_used = 0
        self.local_calls_used = 0

        with open(sops_path, "r", encoding="utf-8") as f:
            self.sops = json.load(f)

    def _call_ollama(self, prompt: str, image_bgr=None, timeout: int = 180) -> str:
        payload: Dict[str, Any] = {
            "model": self.ollama_model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "keep_alive": "30m",
            "format": "json",
            "options": {"temperature": 0.1, "num_predict": 700},
        }
        if image_bgr is not None:
            h, w = image_bgr.shape[:2]
            if w > 640:
                image_bgr = cv2.resize(image_bgr, (640, int(h * 640 / w)))
            ok, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ok:
                payload["messages"][0]["images"] = [base64.b64encode(buf.tobytes()).decode("utf-8")]

        resp = requests.post(f"{self.ollama_host}/api/chat", json=payload, timeout=timeout)
        resp.raise_for_status()
        self.local_calls_used += 1
        return resp.json()["message"]["content"]

    def analyze_zone_crop(self, crop_bgr, zone_name: str, customer_id: str, is_critical_8pt: bool = False) -> Dict[str, Any]:
        """
        Inspects a cropped zone snapshot locally via Ollama 'audi-auditor'.
        Only escalates to the 4-key Gemini pool if confidence is LOW on a critical 8-pt SOP.
        """
        prompt = (
            f"Zone: {zone_name} | Active Customer: {customer_id}\n"
            "Describe objectively in JSON what is physically happening in this cropped zone:\n"
            '{"observation": "<1 concise factual sentence>", '
            '"customer_performing_action": true/false, '
            '"staff_present": true/false, '
            '"confidence": "HIGH" or "LOW"}'
        )
        source_tier = "Ollama-Local"
        raw_text = ""
        try:
            raw_text = self._call_ollama(prompt, image_bgr=crop_bgr)
            parsed = self._extract_json(raw_text)
        except Exception as e:
            logger.warning(f"Local Ollama crop check failed ({e}).")
            parsed = {"observation": raw_text or "Zone dwell observed", "confidence": "LOW"}

        if (
            is_critical_8pt
            and parsed.get("confidence") == "LOW"
            and self.cloud_calls_used < self.max_cloud_calls
        ):
            try:
                cloud_text = self.rotator.call_gemini(prompt, image_bgr=crop_bgr)
                self.cloud_calls_used += 1
                parsed = self._extract_json(cloud_text)
                source_tier = "Gemini-4Key-TieBreaker"
            except Exception as e:
                logger.warning(f"Cloud tie-breaker skipped: {e}")

        parsed["source_tier"] = source_tier
        return parsed

    def score_customer_journey(
        self,
        customer_id: str,
        group_id: str,
        day_type: str,
        duration_minutes: float,
        rough_observations: List[str],
    ) -> Dict[str, Any]:
        """
        Reads Tab 1 (Calculation Rough Sheet) rows for a completed customer visit
        and evaluates all 19 SOP parameters (100 pts) + Scenarios S1-S4 locally via Ollama.
        """
        logs_text = "\n".join(f"- {obs}" for obs in rough_observations)
        params_summary = "\n".join(
            f"{p['id']} ({p['weight']} pts): {p['name']} -> {p['criteria']}"
            for p in self.sops["parameters"]
        )

        prompt = f"""
Evaluate this completed customer visit from Tab 1 (Calculation Rough Sheet) against the 19 Store SOP Parameters.
Customer: {customer_id} | Group: {group_id} | Day: {day_type} | Duration: {duration_minutes:.1f} mins

TAB 1 RAW OBSERVATIONS:
{logs_text}

SOP PARAMETERS:
{params_summary}

RULES:
- Ignore simple hand gesturing/pointing.
- Sleep Lab (P06, 8 pts) ONLY passes if the customer themselves touched & flipped the acrylic.
- Mattress Experienced (P09, 8 pts) ONLY passes if customer lay down on >= 3 mattresses.
- Non-Mall 3-min exception: If Duration <= 3.0 mins, flag "is_3min_exception": true.
- Tag applicable scenarios from: S1_Mattress_Customer, S2_Peak_Occupancy, S3_Direct_Sofa, S4_Chair_Desk_Mandate.

Return ONLY valid JSON:
{{
  "is_3min_exception": false,
  "scenarios_triggered": ["S1_Mattress_Customer"],
  "scenario_notes": "<short 1-line insight for Weekday vs Weekend comparison>",
  "parameter_results": {{
    "P01": {{"status": "PASS" or "FAIL", "evidence": "<short quote from Tab 1>"}},
    ...all P01 through P19...
  }}
}}
"""
        raw = ""
        try:
            raw = self._call_ollama(prompt, timeout=180)
            data = self._extract_json(raw)
        except Exception as e:
            logger.warning(f"Ollama scoring failed ({e}); falling back to 4-key Gemini.")
            if self.cloud_calls_used < self.max_cloud_calls:
                raw = self.rotator.call_gemini(prompt)
                self.cloud_calls_used += 1
                data = self._extract_json(raw)
            else:
                data = {"is_3min_exception": duration_minutes <= 3.0, "scenarios_triggered": [], "parameter_results": {}}

        return data

    @staticmethod
    def _extract_json(text: str) -> Dict[str, Any]:
        cleaned = text.strip()
        if "```" in cleaned:
            parts = cleaned.split("```")
            for p in parts:
                p_strip = p.strip()
                if p_strip.startswith("json"):
                    p_strip = p_strip[4:].strip()
                if p_strip.startswith("{"):
                    cleaned = p_strip
                    break
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1:
            cleaned = cleaned[start : end + 1]
        return json.loads(cleaned)
