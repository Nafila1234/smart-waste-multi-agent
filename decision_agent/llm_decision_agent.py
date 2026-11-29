"""Groq-based decision module with deterministic safety overrides."""

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

try:
    from decision_agent.config import FILL_THRESHOLD, PRIORITIES
except ModuleNotFoundError:
    from decision_agent.config_agent import FILL_THRESHOLD, PRIORITIES


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "openai/gpt-oss-120b"

VALID_PRIORITIES = {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
VALID_ACTIONS = {
    "MONITOR",
    "SCHEDULE_COLLECTION",
    "COLLECT",
    "IMMEDIATE_COLLECTION",
}


class LLMDecisionAgent:
    def __init__(self, api_key=None, client=None, model_name=MODEL_NAME):
        load_dotenv(PROJECT_ROOT / ".env", override=False)

        api_key = api_key or os.getenv("GROQ_API_KEY")
        if client is None and not api_key:
            raise ValueError("GROQ_API_KEY is not configured.")

        self.client = client or Groq(api_key=api_key)
        self.model_name = model_name

    @staticmethod
    def _base_fields(prediction, visual, hazard, overflow):
        return {
            "bin_id": prediction.get("bin_id"),
            "current_fill": float(prediction.get("current_fill", 0.0)),
            "predicted_fill": prediction.get("predicted_fill_10min"),
            "remaining_time_minutes": prediction.get(
                "remaining_time_minutes"
            ),
            "waste_type": visual.get("waste_type", "unknown"),
            "visual_confidence": visual.get("confidence"),
            "hazard_detected": bool(hazard),
            "overflow_detected": bool(overflow),
            "tree_prediction": int(
                prediction.get("tree_collection_prediction", 0) or 0
            ),
            "regression_prediction": bool(
                prediction.get("regression_collection_prediction", False)
            ),
            "prediction_conflict": bool(
                prediction.get("prediction_conflict", False)
            ),
        }

    def _safety_decision(self, prediction, visual, sensor):
        """Apply safety and fill-threshold rules without calling the LLM."""
        waste_type = str(
            visual.get("waste_type", "unknown")
        ).strip().lower()

        hazard = bool(
            sensor.get("hazard_detected", False)
            or visual.get("hazard_detected", False)
            or waste_type == "battery"
        )
        overflow = bool(sensor.get("overflow_flag", False))

        base = self._base_fields(
            prediction,
            visual,
            hazard,
            overflow,
        )

        if hazard:
            return {
                **base,
                "collection_required": True,
                "priority": "CRITICAL",
                "priority_value": PRIORITIES["CRITICAL"],
                "action": "IMMEDIATE_COLLECTION",
                "reason": "Hazardous waste was indicated by the visual or sensor input.",
                "decision_source": "SAFETY_RULE",
                "llm_used": False,
            }

        if overflow:
            return {
                **base,
                "collection_required": True,
                "priority": "CRITICAL",
                "priority_value": PRIORITIES["CRITICAL"],
                "action": "IMMEDIATE_COLLECTION",
                "reason": "The overflow sensor indicates that the bin is overflowing.",
                "decision_source": "SAFETY_RULE",
                "llm_used": False,
            }

        current_fill = base["current_fill"]
        if current_fill >= FILL_THRESHOLD:
            return {
                **base,
                "collection_required": True,
                "priority": "HIGH",
                "priority_value": PRIORITIES["HIGH"],
                "action": "COLLECT",
                "reason": (
                    f"Current fill reached the {FILL_THRESHOLD}% "
                    "collection threshold."
                ),
                "decision_source": "SAFETY_RULE",
                "llm_used": False,
            }

        return None

    @staticmethod
    def _validate_response(result, prediction):
        if not isinstance(result, dict):
            raise ValueError("The LLM response must be a JSON object.")

        required = {
            "collection_required",
            "priority",
            "action",
            "reason",
        }
        missing = required - result.keys()
        if missing:
            raise ValueError(
                f"LLM response is missing fields: {sorted(missing)}"
            )

        if not isinstance(result["collection_required"], bool):
            raise ValueError("collection_required must be Boolean.")

        priority = str(result["priority"]).strip().upper()
        action = str(result["action"]).strip().upper()
        reason = result["reason"]

        if priority not in VALID_PRIORITIES:
            raise ValueError("LLM returned an invalid priority.")
        if action not in VALID_ACTIONS:
            raise ValueError("LLM returned an invalid action.")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("LLM returned an empty decision reason.")

        collecting = result["collection_required"]

        if collecting and (priority == "LOW" or action == "MONITOR"):
            raise ValueError("Inconsistent collection decision.")
        if not collecting and (priority != "LOW" or action != "MONITOR"):
            raise ValueError("A no-collection result must use LOW/MONITOR.")
        if priority == "CRITICAL" or action == "IMMEDIATE_COLLECTION":
            raise ValueError(
                "Critical decisions must come from deterministic safety rules."
            )

        tree_signal = bool(
            int(prediction.get("tree_collection_prediction", 0) or 0)
        )
        regression_signal = bool(
            prediction.get("regression_collection_prediction", False)
        )

        if tree_signal and regression_signal and not collecting:
            raise ValueError(
                "Both model signals require collection scheduling."
            )

        result["priority"] = priority
        result["action"] = action
        result["reason"] = reason.strip()
        return result

    def evaluate_bin(self, prediction, visual, sensor):
        prediction = prediction or {}
        visual = visual or {}
        sensor = sensor or {}

        safety_result = self._safety_decision(
            prediction,
            visual,
            sensor,
        )
        if safety_result is not None:
            return safety_result

        context = {
            "prediction": prediction,
            "visual": visual,
            "sensor": sensor,
            "collection_threshold_percent": FILL_THRESHOLD,
        }

        system_prompt = f"""
You are a decision-support component for urban waste collection.
Use only the supplied prediction, image classification and sensor data.
Do not invent data.

Safety and current-fill checks have already been applied deterministically.
Do not return CRITICAL or IMMEDIATE_COLLECTION; those are reserved for
deterministic hazard and overflow overrides.

The collection threshold is {FILL_THRESHOLD}%.
If both the Decision Tree and regression signals are positive, collection
must be scheduled with HIGH priority.
For a collection decision, do not use LOW priority or MONITOR.
For a no-collection decision, use LOW priority and MONITOR.

Return only a JSON object with:
{{
  "collection_required": true,
  "priority": "MEDIUM",
  "action": "SCHEDULE_COLLECTION",
  "reason": "Short explanation based only on the provided data."
}}

Allowed priorities: LOW, MEDIUM, HIGH.
Allowed actions: MONITOR, SCHEDULE_COLLECTION, COLLECT.
"""

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": json.dumps(context, default=str),
                },
            ],
            response_format={"type": "json_object"},
            max_completion_tokens=2048,
        )

        if not response.choices:
            raise ValueError("Groq returned no response choices.")

        raw = response.choices[0].message.content
        if not raw:
            raise ValueError("Groq returned an empty response.")

        result = self._validate_response(
            json.loads(raw),
            prediction,
        )

        base = self._base_fields(
            prediction,
            visual,
            hazard=False,
            overflow=False,
        )

        return {
            **base,
            "collection_required": result["collection_required"],
            "priority": result["priority"],
            "priority_value": PRIORITIES[result["priority"]],
            "action": result["action"],
            "reason": result["reason"],
            "decision_source": "GROQ_LLM",
            "llm_used": True,
        }
