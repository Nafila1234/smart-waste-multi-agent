"""Coordinator for the waste-classification and collection-planning system."""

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
    """
    Connect prediction, vision, decision, and route-optimization components.

    decision_mode:
        "auto"          Use Groq when configured; otherwise use rules.
        "llm"           Try Groq; use rules on failure if llm_fallback=True.
        "deterministic" Use the deterministic Decision Agent only.

    Passing decision_agent explicitly injects that agent and disables
    automatic LLM selection. This preserves support for existing tests.
    """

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
        self.llm_initialization_error = None
        self.llm_runtime_error = None
        self.llm_decision_agent = None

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
                from integration.visual_adapter import VisualAdapter
                visual_adapter = VisualAdapter(str(weights_path))

        self.prediction_agent = prediction_agent
        self.routing_agent = routing_agent
        self.visual_adapter = visual_adapter

        # A specifically injected agent is respected for tests or custom use.
        if decision_agent is not None:
            self.deterministic_decision_agent = decision_agent
            self.decision_agent = decision_agent
            self.decision_mode = "injected"
            self.llm_enabled = False
            return

        from decision_agent.decision_agent import DecisionAgent

        self.deterministic_decision_agent = DecisionAgent()
        self.decision_agent = self.deterministic_decision_agent
        self.decision_mode = "deterministic"
        self.llm_enabled = False

        if decision_mode == "deterministic":
            return

        try:
            from decision_agent.llm_decision_agent import LLMDecisionAgent

            self.llm_decision_agent = LLMDecisionAgent(
                api_key=llm_api_key
            )
            self.decision_agent = self.llm_decision_agent
            self.decision_mode = "llm"
            self.llm_enabled = True

        except Exception as exc:
            # Do not expose an API key or provider response in the UI.
            self.llm_initialization_error = type(exc).__name__

            if not self.llm_fallback:
                raise

            self.decision_agent = self.deterministic_decision_agent
            self.decision_mode = "deterministic_fallback"
            self.llm_enabled = False

    def analyze_visual(self, record):
        """Return the image/classification result for one bin."""
        if record.get("image") is not None:
            if self.visual_adapter is None:
                raise RuntimeError(
                    "An image was supplied, but the Vision Agent model "
                    "or visual adapter is unavailable."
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

        # Treat the battery class as a conservative safety heuristic.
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
        """Use the selected decision implementation with safe fallback."""
        if self.llm_decision_agent is not None:
            try:
                result = self.llm_decision_agent.evaluate_bin(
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
            result["llm_fallback_reason"] = (
                "The LLM was not available when the Coordinator started; "
                "deterministic rules were used."
            )
        else:
            result.setdefault("decision_source", "DETERMINISTIC_RULES")
            result["llm_used"] = False

        return result

    def process_bin(self, record):
        """Process one bin through vision, prediction, and decision stages."""
        required_fields = [
            "bin_id",
            "current",
            "latitude",
            "longitude",
        ]
        missing = [
            field for field in required_fields
            if field not in record
        ]
        if missing:
            raise ValueError(f"Missing bin fields: {missing}")

        visual = self.analyze_visual(record)

        current = dict(record["current"])
        current["bin_id"] = record["bin_id"]

        prediction = self.prediction_agent.predict_bin(
            current,
            record.get("previous"),
        )

        # Propagate the visual battery signal to both decision implementations.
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
        decision["needs_review"] = bool(visual["needs_review"])
        decision["remaining_time_minutes"] = prediction.get(
            "remaining_time_minutes"
        )

        # Retain signals for the interface even if the LLM response itself
        # only contains collection_required, priority, action, and reason.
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
        """Process bins, record per-bin failures, and calculate a route."""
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
        review_bins = [
            decision["bin_id"]
            for decision in decisions
            if decision.get("needs_review")
        ]

        if self.llm_enabled:
            llm_status = (
                "Groq LLM enabled for non-safety decisions. "
                "Hazard, overflow, and fill-threshold overrides remain deterministic."
            )
        elif self.llm_initialization_error:
            llm_status = (
                "Groq LLM unavailable at startup; deterministic rules are active."
            )
        else:
            llm_status = "Deterministic decision rules are active."

        return {
            "decisions": decisions,
            "route": route_result,
            "needs_review": review_bins,
            "errors": errors,
            "llm_enabled": self.llm_enabled,
            "decision_mode": self.decision_mode,
            "llm_status": llm_status,
        }
