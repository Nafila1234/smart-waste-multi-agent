"""Groq-backed decision module with deterministic safety overrides."""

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
    """Use Groq for non-safety decisions; keep hard rules deterministic."""

    def __init__(self, api_key=None, client=None, model_name=MODEL_NAME):
        # Load a local .env if available; Streamlit Cloud uses the explicit key.
        load_dotenv(PROJECT_ROOT / ".env", override=False)

        resolved_key = api_key or os.getenv("GROQ_API_KEY")

        if client is None and not resolved_key:
            raise ValueError("GROQ_API_KEY is not configured.")

        self.client = client or Groq(api_key=resolved_key)
        self.model_name = model_name

    @staticmethod
    def _result_fields(prediction, visual, hazard, overflow):
        """Common result fields used by the interface and route optimizer."""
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
                prediction.get(
                    "prediction_conflict",
                    False,
                )
            ),
        }

    def _safety_decision(self, prediction, visual, sensor):
        """
        Apply non-LLM safety and current-fill rules first.

        Battery-class images are treated conservatively as a hazard, matching
        the project's Coordinator behavior.
        """
        waste_type = str(
            visual.get("waste_type", "unknown")
        ).strip().lower()

        visual_hazard = bool(
            visual.get("hazard_detected", False)
            or waste_type == "battery"
        )
        sensor_hazard = bool(sensor.get("hazard_detected", False))
        hazard = visual_hazard or sensor_hazard
        overflow = bool(sensor.get("overflow_flag", False))

        common = self._result_fields(
            prediction,
            visual,
            hazard,
            overflow,
        )

        if hazard:
            reason = (
                "Hazardous waste indicated by the battery-class visual "
                "prediction and/or sensor data."
            )
            return {
                **common,
                "collection_required": True,
                "priority": "CRITICAL",
                "priority_value": PRIORITIES["CRITICAL"],
                "action": "IMMEDIATE_COLLECTION",
                "reason": reason,
                "decision_source": "SAFETY_RULE",
                "llm_used": False,
            }

        if overflow:
            return {
                **common,
                "collection_required": True,
                "priority": "CRITICAL",
                "priority_value": PRIORITIES["CRITICAL"],
                "action": "IMMEDIATE_COLLECTION",
                "reason": "The overflow sensor indicates an overflow.",
                "decision_source": "SAFETY_RULE",
                "llm_used": False,
            }

        current_fill = common["current_fill"]
        if current_fill >= FILL_THRESHOLD:
            return {
                **common,
                "collection_required": True,
                "priority": "HIGH",
                "priority_value": PRIORITIES["HIGH"],
                "action": "COLLECT",
                "reason": (
                    f"Current fill level reached the "
                    f"{FILL_THRESHOLD}% collection threshold."
                ),
                "decision_source": "SAFETY_RULE",
                "llm_used": False,
            }

        return None

    @staticmethod
    def _validate_result(result, prediction):
        """Validate the LLM's JSON fields and basic decision consistency."""
        if not isinstance(result, dict):
            raise ValueError("The LLM response must be a JSON object.")

        required_fields = {
            "collection_required",
            "priority",
            "action",
            "reason",
        }
        missing = required_fields - result.keys()
        if missing:
            raise ValueError(
                f"The LLM response is missing fields: {sorted(missing)}"
            )

        if not isinstance(result["collection_required"], bool):
            raise ValueError("collection_required must be a Boolean.")

        priority = str(result["priority"]).strip().upper()
        action = str(result["action"]).strip().upper()
        reason = result["reason"]

        if priority not in VALID_PRIORITIES:
            raise ValueError("The LLM returned an invalid priority.")

        if action not in VALID_ACTIONS:
            raise ValueError("The LLM returned an invalid action.")

        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("The LLM returned an empty or invalid reason.")

        if result["collection_required"]:
            if priority == "LOW":
                raise ValueError(
                    "A collection decision cannot have LOW priority."
                )
            if action in {"MONITOR", "IMMEDIATE_COLLECTION"}:
                raise ValueError(
                    "The LLM returned an inconsistent collection action."
                )
            if priority == "CRITICAL":
                raise ValueError(
                    "CRITICAL priority is reserved for deterministic "
                    "hazard and overflow overrides."
                )
        else:
            if priority != "LOW" or action != "MONITOR":
                raise ValueError(
                    "A non-collection decision must use LOW / MONITOR."
                )

        tree_signal = bool(
            int(prediction.get("tree_collection_prediction", 0) or 0)
        )
        regression_signal = bool(
            prediction.get("regression_collection_prediction", False)
        )

        # Do not allow the LLM to disregard agreement between both model
        # signals. The Coordinator will use deterministic fallback if this
        # validation fails.
        if tree_signal and regression_signal and not result["collection_required"]:
            raise ValueError(
                "Both model signals indicate collection, but the LLM "
                "returned no collection."
            )

        result["priority"] = priority
        result["action"] = action
        result["reason"] = reason.strip()

        return result

    def evaluate_bin(self, prediction, visual, sensor):
        """Return a validated decision for one bin."""
        sensor = sensor or {}
        visual = visual or {}
        prediction = prediction or {}

        # Safety and current-fill rules are applied before any API call.
        safety_result = self._safety_decision(
            prediction,
            visual,
            sensor,
        )
        if safety_result is not None:
            return safety_result

        common = self._result_fields(
            prediction,
            visual,
            hazard=False,
            overflow=False,
        )

        context = {
            "fill_threshold_percent": FILL_THRESHOLD,
            "prediction": prediction,
            "visual": visual,
            "sensor": sensor,
            "decision_constraints": {
                "both_tree_and_regression_positive": (
                    "Collection must be scheduled with HIGH priority."
                ),
                "current_fill_at_or_above_threshold": (
                    "Already handled by deterministic rule."
                ),
                "hazard_or_overflow": (
                    "Already handled by deterministic critical override."
                ),
                "no_collection": "Use LOW priority and MONITOR action.",
                "do_not_invent": (
                    "Use only facts present in the supplied input."
                ),
            },
        }

        system_prompt = f"""
You are a decision-support module for urban waste collection.

Make a concise collection decision using only the supplied prediction,
visual, and sensor data. Do not invent readings, hazards, or facts.

Deterministic safety rules have already been applied:
- Hazard and overflow cases are handled outside the LLM as CRITICAL.
- Current fill at or above {FILL_THRESHOLD}% is handled outside the LLM.
- If both the Decision Tree and Linear Regression indicate collection,
  collection is required and the priority must be HIGH.
- For a collection decision, do not use LOW priority or MONITOR.
- For a no-collection decision, use LOW priority and MONITOR.
- Do not choose CRITICAL or IMMEDIATE_COLLECTION; those are reserved for
  deterministic hazard and overflow overrides.

Choose only:
Priorities: LOW, MEDIUM, HIGH.
Actions: MONITOR, SCHEDULE_COLLECTION, COLLECT.

Return only one valid JSON object with exactly these fields:
{{
  "collection_required": true,
  "priority": "MEDIUM",
  "action": "SCHEDULE_COLLECTION",
  "reason": "Brief explanation based only on the supplied data."
}}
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

        raw_result = response.choices[0].message.content
        if not raw_result:
            raise ValueError("Groq returned an empty response.")

        result = self._validate_result(
            json.loads(raw_result),
            prediction,
        )

        return {
            **common,
            "collection_required": result["collection_required"],
            "priority": result["priority"],
            "priority_value": PRIORITIES[result["priority"]],
            "action": result["action"],
            "reason": result["reason"],
            "decision_source": "GROQ_LLM",
            "llm_used": True,
        }
