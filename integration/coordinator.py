"""Coordinator for vision, prediction, decisions, and route optimization."""

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

DEFAULT_WEIGHTS = (
    BASE_DIR
    / "prediction_agent"
    / "models"
    / "vision_agent_resnet18_dedup.pkl"
)

REVIEW_THRESHOLD = 0.80
HAZARDOUS_CLASSES = {"battery"}

UNKNOWN_VISUAL = {
    "waste_type": "unknown",
    "confidence": None,
    "hazard_detected": False,
}


class Coordinator:
    """Coordinate the task agents and route-optimization module."""

    VALID_DECISION_MODES = {"auto", "llm", "deterministic"}

    def __init__(
        self,
        depot_latitude=36.7500,
        depot_longitude=3.0500,
        weights_path=DEFAULT_WEIGHTS,
        review_threshold=REVIEW_THRESHOLD,
        prediction_agent=None,
        decision_agent=None,
        routing_agent=None,
        visual_adapter=None,
        decision_mode="auto",
        llm_api_key=None,
        llm_fallback=True,
    ):
        decision_mode = str(decision_mode).strip().lower()
        if decision_mode not in self.VALID_DECISION_MODES:
            raise ValueError(
                "decision_mode must be 'auto', 'llm', or 'deterministic'."
            )

        self.review_threshold = float(review_threshold)
        self.llm_fallback = bool(llm_fallback)
        self.llm_enabled = False
        self.llm_status = "Deterministic decision rules are active."
        self.llm_runtime_error = None
        self.llm_initialization_error = None

        if prediction_agent is None:
            from prediction_agent.prediction_agent import PredictionAgent
            prediction_agent = PredictionAgent()

        if routing_agent is None:
            from routing_agent.routing_module import RoutingAgent
            routing_agent = RoutingAgent(
                depot_latitude,
                depot_longitude,
            )

        if visual_adapter is None and weights_path:
            weights_path = Path(weights_path)
            if weights_path.exists():
                try:
                    from integration.visual_adapter import VisualAdapter
                    visual_adapter = VisualAdapter(str(weights_path))
                except Exception as exc:
                    self.vision_initialization_error = type(exc).__name__
                    visual_adapter = None
            else:
                self.vision_initialization_error = "Weights file not found"
        else:
            self.vision_initialization_error = None

        self.prediction_agent = prediction_agent
        self.routing_agent = routing_agent
        # Alias retained for code that calls this component a route optimizer.
        self.route_optimizer = routing_agent
        self.visual_adapter = visual_adapter

        # A supplied agent is useful for tests and takes precedence.
        if decision_agent is not None:
            self.deterministic_decision_agent = decision_agent
            self.decision_agent = decision_agent
            self.decision_mode = "injected"
            self.llm_status = "An injected decision agent is active."
            return

        from decision_agent.decision_agent import DecisionAgent
        self.deterministic_decision_agent = DecisionAgent()
        self.decision_agent = self.deterministic_decision_agent
        self.decision_mode = "deterministic"

        if decision_mode == "deterministic":
            self.llm_status = "Deterministic decision rules are active."
            return

        try:
            from decision_agent.llm_decision_agent import LLMDecisionAgent

            self.llm_decision_agent = LLMDecisionAgent(
                api_key=llm_api_key
            )
            self.decision_agent = self.llm_decision_agent
            self.decision_mode = "llm"
            self.llm_enabled = True
            self.llm_status = (
                "Groq LLM is enabled for non-safety decisions. "
                "Hazard, overflow, and fill-threshold overrides remain deterministic."
            )

        except Exception as exc:
            self.llm_initialization_error = type(exc).__name__
            self.llm_decision_agent = None

            if not self.llm_fallback:
                raise

            self.decision_agent = self.deterministic_decision_agent
            self.decision_mode = "deterministic_fallback"
            self.llm_enabled = False
            self.llm_status = (
                "Groq LLM is unavailable; deterministic decision rules "
                "are being used."
            )

    def analyze_visual(self, record):
        """Return normalized visual information for one bin."""
        if record.get("image") is not None:
            if self.visual_adapter is None:
                raise RuntimeError(
                    "An image was supplied, but the vision model or "
                    "visual adapter is unavailable."
                )
            visual = dict(self.visual_adapter.analyze(record["image"]))

        elif record.get("visual"):
            visual = dict(record["visual"])

        else:
            visual = dict(UNKNOWN_VISUAL)

        waste_type = str(
            visual.get("waste_type", "unknown")
        ).strip().lower()

        confidence = visual.get("confidence")
        if confidence is not None:
            confidence = float(confidence)

        visual["waste_type"] = waste_type
        visual["confidence"] = confidence

        # Conservative class-based safety rule used in the project.
        visual["hazard_detected"] = bool(
            visual.get("hazard_detected", False)
            or waste_type in HAZARDOUS_CLASSES
        )

        visual["needs_review"] = (
            waste_type == "unknown"
            or (
                confidence is not None
                and confidence < self.review_threshold
            )
        )

        return visual

    def _evaluate_decision(self, prediction, visual, sensor):
        """Call the selected decision component and fall back safely."""
        llm_agent = getattr(self, "llm_decision_agent", None)

        if llm_agent is not None:
            try:
                result = llm_agent.evaluate_bin(
                    prediction,
                    visual,
                    sensor,
                )
                result.setdefault("decision_source", "GROQ_LLM")
                result.setdefault(
                    "llm_used",
                    result["decision_source"] == "GROQ_LLM",
                )
                return result

            except Exception as exc:
                self.llm_runtime_error = type(exc).__name__

                if not self.llm_fallback:
                    raise

                result = self.deterministic_decision_agent.evaluate_bin(
                    prediction,
                    visual,
                    sensor,
                )
                result["decision_source"] = "DETERMINISTIC_FALLBACK"
                result["llm_used"] = False
                result["llm_fallback_reason"] = (
                    "The LLM request or response validation failed; "
                    "deterministic rules were used."
                )
                return result

        result = self.deterministic_decision_agent.evaluate_bin(
            prediction,
            visual,
            sensor,
        )

        if self.decision_mode == "injected":
            result.setdefault("decision_source", "INJECTED_AGENT")
        elif self.llm_initialization_error:
            result["decision_source"] = "DETERMINISTIC_FALLBACK"
            result["llm_used"] = False
        else:
            result.setdefault("decision_source", "DETERMINISTIC_RULES")
            result["llm_used"] = False

        return result

    def process_bin(self, record):
        """Run vision, prediction, and decision components for one bin."""
        required_fields = [
            "bin_id",
            "current",
            "latitude",
            "longitude",
        ]
        missing_fields = [
            field for field in required_fields
            if field not in record
        ]
        if missing_fields:
            raise ValueError(
                f"Missing bin fields: {missing_fields}"
            )

        visual = self.analyze_visual(record)

        current = dict(record["current"])
        current["bin_id"] = record["bin_id"]

        prediction = self.prediction_agent.predict_bin(
            current,
            record.get("previous"),
        )

        # Pass visual battery classification to the decision component as
        # a hazard signal as well as retaining it in the visual dictionary.
        sensor = dict(record.get("sensor") or {})
        sensor["hazard_detected"] = bool(
            sensor.get("hazard_detected", False)
            or visual.get("hazard_detected", False)
        )
        sensor["overflow_flag"] = bool(
            sensor.get("overflow_flag", False)
        )

        decision = self._evaluate_decision(
            prediction,
            visual,
            sensor,
        )

        decision["latitude"] = float(record["latitude"])
        decision["longitude"] = float(record["longitude"])
        decision["visual_confidence"] = visual.get("confidence")
        decision["needs_review"] = bool(
            visual.get("needs_review", False)
            or prediction.get("prediction_conflict", False)
        )
        decision["remaining_time_minutes"] = prediction.get(
            "remaining_time_minutes"
        )

        decision.setdefault(
            "tree_prediction",
            prediction.get("tree_collection_prediction", 0),
        )
        decision.setdefault(
            "regression_prediction",
            prediction.get("regression_collection_prediction", False),
        )
        decision.setdefault(
            "prediction_conflict",
            prediction.get("prediction_conflict", False),
        )

        return decision

    def run(self, bins_data):
        """Process bins, report per-bin errors, then calculate a route."""
        decisions = []
        errors = []

        for record in bins_data:
            try:
                decisions.append(self.process_bin(record))
            except Exception as exc:
                errors.append({
                    "bin_id": record.get("bin_id"),
                    "error": str(exc),
                })

        route_result = self.routing_agent.plan_route(decisions)

        if self.llm_runtime_error:
            status = (
                "One or more Groq requests failed; deterministic fallback "
                f"was used for affected bins ({self.llm_runtime_error})."
            )
        else:
            status = self.llm_status

        return {
            "decisions": decisions,
            "route": route_result,
            "needs_review": [
                decision["bin_id"]
                for decision in decisions
                if decision.get("needs_review")
            ],
            "errors": errors,
            "llm_enabled": self.llm_enabled,
            "decision_mode": self.decision_mode,
            "llm_status": status,
        }
