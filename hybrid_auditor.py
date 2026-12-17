"""
Local-Only Store Auditor Engine:
1. Primary ($0 Token): Local Ollama ('godseye-auditor:latest' based on qwen2.5vl:3b).
2. Optional Second Opinion: Optional second local Ollama model (OLLAMA_SECONDARY_MODEL);
   otherwise low-confidence 8-pt items are explicitly marked `needs_review=True`.
No cloud APIs, no API keys, no paid services.
"""
import os
import json
import logging
import base64
import requests
import cv2
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger("LocalAuditor")


class HybridAuditor:
    """100% local Ollama vision & SOP scorer (class name preserved for backwards compatibility)."""

    def __init__(self, sops_path: str = "audit_sops.json"):
        self.ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        self.ollama_model = os.getenv("OLLAMA_MODEL", "godseye-auditor:latest")
        self.secondary_model = os.getenv("OLLAMA_SECONDARY_MODEL", "").strip()
        self.keep_alive = os.getenv("OLLAMA_KEEP_ALIVE", "0")
        self.local_calls_used = 0
        self.secondary_calls_used = 0

        with open(sops_path, "r", encoding="utf-8") as f:
            self.sops = json.load(f)

    def _call_ollama(
        self,
        prompt: str,
        image_bgr=None,
        timeout: int = 180,
        model: Optional[str] = None,
        keep_alive: Optional[str] = None,
    ) -> str:
        target_model = model or self.ollama_model
        ka = self.keep_alive if keep_alive is None else keep_alive
        # keep_alive=0 releases the 3-4 GB vision model from RAM between passes on 16 GB i3-1315U
        ka_val: Any = 0 if str(ka) == "0" else ka

        payload: Dict[str, Any] = {
            "model": target_model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "keep_alive": ka_val,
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
        if target_model == self.ollama_model:
            self.local_calls_used += 1
        else:
            self.secondary_calls_used += 1
        return resp.json()["message"]["content"]

    def analyze_zone_crop(self, crop_bgr, zone_name: str, customer_id: str, is_critical_8pt: bool = False) -> Dict[str, Any]:
        """
        Inspects a cropped zone snapshot locally via Ollama.
        If confidence is LOW on a critical 8-pt SOP, optionally checks a second local model
        or marks `needs_review=True`. Never calls any cloud API.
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

        needs_review = str(parsed.get("confidence", "LOW")).upper() != "HIGH"
        if is_critical_8pt and needs_review and self.secondary_model:
            try:
                second_text = self._call_ollama(prompt, image_bgr=crop_bgr, model=self.secondary_model)
                second_parsed = self._extract_json(second_text)
                self.secondary_calls_used += 0  # already counted in _call_ollama
                if (
                    second_parsed.get("customer_performing_action") == parsed.get("customer_performing_action")
                    and str(second_parsed.get("confidence", "")).upper() == "HIGH"
                ):
                    parsed = second_parsed
                    needs_review = False
                    source_tier = f"Ollama-Secondary({self.secondary_model})"
                else:
                    needs_review = True
                    source_tier = "Ollama-Disagreed-NeedsReview"
            except Exception as e:
                logger.warning(f"Secondary local model check failed: {e}")

        parsed["needs_review"] = bool(needs_review)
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
        try:
            raw = self._call_ollama(prompt, timeout=180)
            data = self._extract_json(raw)
        except Exception as e:
            logger.warning(f"Local Ollama scoring failed ({e}); marking needs_review.")
            data = {
                "is_3min_exception": duration_minutes <= 3.0,
                "scenarios_triggered": [],
                "needs_review": True,
                "error": str(e),
                "parameter_results": {},
            }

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
