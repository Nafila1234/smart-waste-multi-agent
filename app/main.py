"""Streamlit interface for the SmartWaste AI demonstration."""

import sys
from pathlib import Path

import folium
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from streamlit_folium import st_folium


# ---------------------------------------------------------------------
# Project path and application imports
# ---------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from integration.coordinator import Coordinator


# ---------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="SmartWaste AI — Urban Waste Management",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------
# Application styling
# ---------------------------------------------------------------------
st.markdown(
    """
    <style>
        header[data-testid="stHeader"] {
            display: none !important;
        }

        #MainMenu,
        footer {
            visibility: hidden !important;
        }

        .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"] {
            background-color: #F8FAFC !important;
            color: #1E293B !important;
        }

        [data-testid="stMain"] h1,
        [data-testid="stMain"] h2,
        [data-testid="stMain"] h3,
        [data-testid="stMain"] h4 {
            color: #0F172A !important;
            font-weight: 800 !important;
        }

        [data-testid="stMain"] p,
        [data-testid="stMain"] label,
        [data-testid="stMain"] [data-testid="stCaptionContainer"],
        [data-testid="stMain"] [data-testid="stCaptionContainer"] * {
            color: #475569 !important;
        }

        [data-testid="stMetric"] {
            background-color: #FFFFFF !important;
            padding: 12px 14px !important;
            border-radius: 12px !important;
            border: 1px solid #CBD5E1 !important;
            box-shadow: 0 2px 4px rgba(0, 0, 0, 0.03) !important;
            min-height: 96px !important;
        }

        [data-testid="stMetricLabel"] * {
            white-space: normal !important;
            color: #475569 !important;
            font-weight: 600 !important;
            font-size: 0.85rem !important;
        }

        [data-testid="stMetricValue"] * {
            color: #0F172A !important;
            font-weight: 800 !important;
            font-size: 1.4rem !important;
        }

        section[data-testid="stSidebar"] {
            background-color: #0F172A !important;
        }

        section[data-testid="stSidebar"] * {
            color: #F8FAFC !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# Cached resources and demo records
# ---------------------------------------------------------------------
@st.cache_resource
def get_system_coordinator():
    """Load the Coordinator and its agents once per Streamlit session."""
    return Coordinator()


@st.cache_resource
def get_regression_slope():
    """Return the trained regression slope in percentage points per minute."""
    model_path = (
        BASE_DIR
        / "prediction_agent"
        / "models"
        / "modele_regression_lineaire.pkl"
    )

    try:
        model = joblib.load(model_path)
        feature_names = list(getattr(model, "feature_names_in_", []))

        if "minutes" not in feature_names:
            return 2.12

        minutes_index = feature_names.index("minutes")
        return float(model.coef_[minutes_index])
    except Exception:
        # Fallback comes from the reported simulated-data fit.
        return 2.12


@st.cache_data
def get_fleet_full_data():
    """
    Return illustrative fleet records for the interface demonstration.

    These records and coordinates are simulated; they are not live sensor
    or GPS observations.
    """
    return [
        {
            "bin_id": "BIN_001",
            "current": {
                "bin_id": "BIN_001",
                "fill_level": 92.0,
                "weight": 35.0,
                "energy_used": 14.0,
                "time_diff": 10,
                "minutes": 30,
                "niveau_initial": 60.0,
            },
            "previous": {"fill_level": 85.0, "weight": 30.0},
            "visual": {
                "waste_type": "Plastic",
                "confidence": 0.94,
                "hazard_detected": False,
            },
            "sensor": {
                "overflow_flag": False,
                "hazard_detected": False,
            },
            "latitude": 36.7538,
            "longitude": 3.0588,
        },
        {
            "bin_id": "BIN_002",
            "current": {
                "bin_id": "BIN_002",
                "fill_level": 98.0,
                "weight": 42.0,
                "energy_used": 18.0,
                "time_diff": 10,
                "minutes": 30,
                "niveau_initial": 70.0,
            },
            "previous": {"fill_level": 90.0, "weight": 38.0},
            "visual": {
                "waste_type": "Battery",
                "confidence": 0.98,
                "hazard_detected": True,
            },
            "sensor": {
                "overflow_flag": True,
                "hazard_detected": True,
            },
            "latitude": 36.7580,
            "longitude": 3.0640,
        },
        {
            "bin_id": "BIN_003",
            "current": {
                "bin_id": "BIN_003",
                "fill_level": 35.0,
                "weight": 12.0,
                "energy_used": 6.0,
                "time_diff": 10,
                "minutes": 0,
                "niveau_initial": 25.0,
            },
            "previous": {"fill_level": 30.0, "weight": 10.0},
            "visual": {
                "waste_type": "Paper",
                "confidence": 0.96,
                "hazard_detected": False,
            },
            "sensor": {
                "overflow_flag": False,
                "hazard_detected": False,
            },
            "latitude": 36.7450,
            "longitude": 3.0380,
        },
        {
            "bin_id": "BIN_004",
            "current": {
                "bin_id": "BIN_004",
                "fill_level": 86.0,
                "weight": 38.0,
                "energy_used": 12.0,
                "time_diff": 10,
                "minutes": 30,
                "niveau_initial": 65.0,
            },
            "previous": {"fill_level": 80.0, "weight": 34.0},
            "visual": {
                "waste_type": "Organic",
                "confidence": 0.99,
                "hazard_detected": False,
            },
            "sensor": {
                "overflow_flag": False,
                "hazard_detected": False,
            },
            "latitude": 36.7620,
            "longitude": 3.0510,
        },
        {
            "bin_id": "BIN_005",
            "current": {
                "bin_id": "BIN_005",
                "fill_level": 68.0,
                "weight": 22.0,
                "energy_used": 8.0,
                "time_diff": 10,
                "minutes": 20,
                "niveau_initial": 50.0,
            },
            "previous": {"fill_level": 60.0, "weight": 18.0},
            "visual": {
                "waste_type": "Glass",
                "confidence": 0.91,
                "hazard_detected": False,
            },
            "sensor": {
                "overflow_flag": False,
                "hazard_detected": False,
            },
            "latitude": 36.7490,
            "longitude": 3.0410,
        },
        {
            "bin_id": "BIN_006",
            "current": {
                "bin_id": "BIN_006",
                "fill_level": 89.0,
                "weight": 36.0,
                "energy_used": 15.0,
                "time_diff": 10,
                "minutes": 30,
                "niveau_initial": 68.0,
            },
            "previous": {"fill_level": 84.0, "weight": 31.0},
            "visual": {
                "waste_type": "Metal",
                "confidence": 0.93,
                "hazard_detected": False,
            },
            "sensor": {
                "overflow_flag": False,
                "hazard_detected": False,
            },
            "latitude": 36.7510,
            "longitude": 3.0480,
        },
    ]


def get_route_optimizer(coordinator):
    """Support the current Coordinator attribute names."""
    return (
        getattr(coordinator, "routing_agent", None)
        or getattr(coordinator, "route_optimizer", None)
    )


def build_route_summary(route_info, decisions, coordinator):
    """
    Return route comparison values.

    If the route result does not include the initial Nearest Neighbour order,
    reconstruct it using the route optimizer's existing method.
    """
    route_info = route_info or {}
    stops = route_info.get("route", []) or []

    optimizer = get_route_optimizer(coordinator)
    depot = getattr(
        optimizer,
        "depot",
        {"latitude": 36.7500, "longitude": 3.0500},
    )

    depot_lat = float(depot.get("latitude", 36.7500))
    depot_lon = float(depot.get("longitude", 3.0500))

    collection_decisions = [
        decision
        for decision in decisions
        if decision.get("collection_required", False)
    ]

    # Prefer metadata from a newer route-module version, if present.
    initial_ids = route_info.get("initial_route_bin_ids")
    initial_route_objects = None

    # Otherwise reconstruct the Nearest Neighbour baseline using the
    # route module methods shown in the supplied source.
    if initial_ids is None and optimizer is not None:
        generate_initial = getattr(optimizer, "generate_initial_route", None)
        if callable(generate_initial):
            try:
                initial_route_objects = generate_initial(collection_decisions)
                initial_ids = [
                    item.get("bin_id", "Unknown")
                    for item in initial_route_objects
                ]
            except Exception:
                initial_route_objects = None
                initial_ids = None

    optimized_ids = route_info.get("optimized_route_bin_ids")
    if optimized_ids is None:
        optimized_ids = [
            stop.get("bin_id", "Unknown")
            for stop in stops
        ]

    total_distance = float(route_info.get("total_distance_km", 0.0))
    return_distance = float(route_info.get("return_distance_km", 0.0))

    baseline_value = route_info.get("baseline_distance_km")
    if baseline_value is not None:
        baseline_distance = float(baseline_value)
    elif initial_route_objects is not None and optimizer is not None:
        calculate_distance = getattr(
            optimizer, "calculate_route_distance", None
        )
        if callable(calculate_distance):
            baseline_distance = float(
                calculate_distance(initial_route_objects)
            )
        else:
            baseline_distance = total_distance
    else:
        baseline_distance = total_distance

    if return_distance == 0.0 and stops and optimizer is not None:
        last_stop = stops[-1]
        distance_function = getattr(optimizer, "calculate_distance", None)
        if callable(distance_function):
            try:
                return_distance = float(
                    distance_function(
                        float(last_stop["latitude"]),
                        float(last_stop["longitude"]),
                        depot_lat,
                        depot_lon,
                    )
                )
            except (KeyError, TypeError, ValueError):
                return_distance = 0.0

    saved_distance = float(
        route_info.get(
            "distance_saved_km",
            baseline_distance - total_distance,
        )
    )

    improvement_percent = float(
        route_info.get(
            "improvement_percent",
            (saved_distance / baseline_distance * 100.0)
            if baseline_distance > 0
            else 0.0,
        )
    )

    iterations = int(route_info.get("optimization_iterations", 0))
    improved = bool(
        route_info.get(
            "optimization_improved",
            saved_distance > 1e-9,
        )
    )

    return {
        "stops": stops,
        "initial_ids": initial_ids or [],
        "optimized_ids": optimized_ids or [],
        "baseline_distance": baseline_distance,
        "total_distance": total_distance,
        "return_distance": return_distance,
        "saved_distance": saved_distance,
        "improvement_percent": improvement_percent,
        "iterations": iterations,
        "improved": improved,
        "depot_latitude": depot_lat,
        "depot_longitude": depot_lon,
    }


def render_route_map(route_summary):
    """Display the optimized simulated route on an OpenStreetMap basemap."""
    stops = route_summary["stops"]
    depot = (
        route_summary["depot_latitude"],
        route_summary["depot_longitude"],
    )

    if not stops:
        st.info("No bins currently require collection.")
        return

    stop_points = [
        (float(stop["latitude"]), float(stop["longitude"]))
        for stop in stops
    ]

    # The line starts at the depot, visits stops in order, and returns
    # to the depot. These are straight coordinate segments, not road paths.
    route_points = [depot] + stop_points + [depot]

    route_map = folium.Map(
        location=depot,
        zoom_start=14,
        tiles="OpenStreetMap",
        control_scale=True,
    )

    # Draw each route leg. The last leg is dashed and marked as the return.
    for index in range(len(route_points) - 1):
        is_return_leg = index == len(route_points) - 2

        folium.PolyLine(
            [route_points[index], route_points[index + 1]],
            color="#DC2626" if is_return_leg else "#2563EB",
            weight=5,
            opacity=0.88,
            dash_array="8, 8" if is_return_leg else None,
            tooltip=(
                "Return leg to Starting Depot"
                if is_return_leg
                else f"Route leg {index + 1}"
            ),
        ).add_to(route_map)

    folium.Marker(
        location=depot,
        tooltip="Starting Depot / Return Depot",
        popup=(
            "<b>Starting Depot</b><br>"
            "The route begins here and returns here at the end."
        ),
        icon=folium.Icon(color="red", icon="home", prefix="fa"),
    ).add_to(route_map)

    priority_colours = {
        "CRITICAL": "#DC2626",
        "HIGH": "#F59E0B",
        "MEDIUM": "#2563EB",
        "LOW": "#10B981",
    }

    for index, stop in enumerate(stops, start=1):
        priority = str(stop.get("priority", "LOW")).upper()
        colour = priority_colours.get(priority, "#2563EB")
        bin_id = str(stop.get("bin_id", f"BIN_{index}"))
        action = str(stop.get("action", "COLLECT"))

        folium.CircleMarker(
            location=[
                float(stop["latitude"]),
                float(stop["longitude"]),
            ],
            radius=9,
            color=colour,
            weight=2,
            fill=True,
            fill_color=colour,
            fill_opacity=0.9,
            tooltip=f"Stop {index}: {bin_id} ({priority})",
            popup=(
                f"<b>Stop {index}: {bin_id}</b><br>"
                f"Priority: {priority}<br>"
                f"Action: {action}"
            ),
        ).add_to(route_map)

    route_map.fit_bounds(route_points)

    st_folium(
        route_map,
        width=None,
        height=560,
        returned_objects=[],
        key="simulated_route_map",
    )


# =================================================
# Sidebar navigation
# =================================================
st.sidebar.title("♻️ SmartWaste AI")
st.sidebar.caption("Urban Multi-Agent Waste System")
st.sidebar.caption("Demonstration data; no live sensor feed.")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "📊 Dashboard",
        "📈 Fill Forecast (Linear Regression)",
        "📷 Optical Sorting (Vision CNN)",
        "🧠 Decisions & LLM Status",
        "🚚 Route Optimization (2-Opt)",
    ],
)

if st.sidebar.button("Refresh demonstration analysis"):
    st.session_state.pop("pipeline_results", None)

# =================================================
# Run the coordinator once per session, or after refresh
# =================================================
try:
    coordinator = get_system_coordinator()
    bins_records = get_fleet_full_data()

    if "pipeline_results" not in st.session_state:
        with st.spinner("Running the demonstration pipeline..."):
            st.session_state["pipeline_results"] = coordinator.run(bins_records)

    pipeline_results = st.session_state["pipeline_results"]
    decisions = pipeline_results.get("decisions", [])
    route_info = pipeline_results.get("route", {}) or {}

except Exception as exc:
    st.error(f"Could not run the demonstration pipeline: {exc}")
    st.stop()


# =================================================
# 1. DASHBOARD
# =================================================
if page == "📊 Dashboard":
    st.title("Urban Waste Management Dashboard")
    st.caption(
        "Demonstration dashboard using simulated bin and sensor records; "
        "it is not live telemetry."
    )

    if not decisions:
        st.warning("No bin decisions were returned by the Coordinator.")
        st.stop()

    total_bins = len(decisions)
    critical_count = sum(
        1 for decision in decisions
        if decision.get("priority") == "CRITICAL"
    )
    to_collect_count = sum(
        1 for decision in decisions
        if decision.get("collection_required", False)
    )
    average_fill = float(
        np.mean([
            float(decision.get("current_fill", 0.0))
            for decision in decisions
        ])
    )

    metric_columns = st.columns(4)
    metric_columns[0].metric("Total bins", str(total_bins))
    metric_columns[1].metric(
        "Critical bins",
        str(critical_count),
        delta=f"{critical_count} urgent",
        delta_color="inverse",
    )
    metric_columns[2].metric("To collect", str(to_collect_count))
    metric_columns[3].metric("Average fill", f"{average_fill:.1f}%")

    st.markdown("---")
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Current Fill Levels (%)")
        figure, axis = plt.subplots(figsize=(6, 3.8))
        figure.patch.set_facecolor("#FFFFFF")
        axis.set_facecolor("#FFFFFF")

        bin_ids = [decision.get("bin_id", "Unknown") for decision in decisions]
        fill_levels = [
            float(decision.get("current_fill", 0.0))
            for decision in decisions
        ]

        bars = axis.bar(
            bin_ids,
            fill_levels,
            color="#3B82F6",
            edgecolor="#2563EB",
            width=0.55,
        )
        axis.set_ylim(0, 115)
        axis.set_ylabel("Fill level (%)", color="#1E293B")
        axis.axhline(
            85,
            color="#EF4444",
            linestyle="--",
            linewidth=1.5,
            label="Threshold (85%)",
        )

        for bar in bars:
            height = bar.get_height()
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                height + 2,
                f"{height:.0f}%",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                color="#0F172A",
            )

        axis.legend(loc="upper right", fontsize=8)
        axis.grid(axis="y", linestyle="--", alpha=0.3)
        plt.tight_layout()
        st.pyplot(figure)
        plt.close(figure)

    with col_right:
        st.subheader("Priority Distribution")
        figure, axis = plt.subplots(figsize=(6, 3.8))
        figure.patch.set_facecolor("#FFFFFF")
        axis.set_facecolor("#FFFFFF")

        priority_counts = (
            pd.Series([
                decision.get("priority", "LOW")
                for decision in decisions
            ])
            .value_counts()
            .reindex(["CRITICAL", "HIGH", "MEDIUM", "LOW"], fill_value=0)
        )

        bars = axis.bar(
            priority_counts.index,
            priority_counts.values,
            color=["#EF4444", "#F59E0B", "#3B82F6", "#10B981"],
            width=0.55,
        )
        axis.set_ylabel("Number of bins", color="#1E293B")
        axis.set_ylim(0, max(int(priority_counts.max()) + 2, 2))

        for bar in bars:
            height = bar.get_height()
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                height + 0.1,
                f"{int(height)}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                color="#0F172A",
            )

        axis.grid(axis="y", linestyle="--", alpha=0.3)
        plt.tight_layout()
        st.pyplot(figure)
        plt.close(figure)

    st.markdown("---")
    st.subheader("Fleet Status Summary")

    overview_table = [
        {
            "Bin ID": decision.get("bin_id", "Unknown"),
            "Waste type": str(decision.get("waste_type", "unknown")).capitalize(),
            "Current fill": f"{float(decision.get('current_fill', 0.0)):.1f}%",
            "Priority": decision.get("priority", "LOW"),
            "Recommended action": decision.get("action", "MONITOR"),
            "Hazard": (
                "Yes"
                if decision.get("hazard_detected", False)
                else "No"
            ),
            "Collection required": (
                "Yes"
                if decision.get("collection_required", False)
                else "No"
            ),
        }
        for decision in decisions
    ]

    st.dataframe(
        pd.DataFrame(overview_table),
        use_container_width=True,
        hide_index=True,
    )


# =================================================
# 2. FILL FORECAST
# =================================================
elif page == "📈 Fill Forecast (Linear Regression)":
    threshold = 85
    slope = get_regression_slope()

    st.title("Prediction Agent — Linear Regression")
    st.caption(
        f"Fill-level forecast and estimated time to the "
        f"{threshold}% collection threshold. "
        f"Simulated-data slope: {slope:.2f} percentage points/minute."
    )

    if not decisions:
        st.warning("No prediction results were returned.")
        st.stop()

    current_levels = [
        float(decision.get("current_fill", 0.0))
        for decision in decisions
    ]

    predicted_levels = [
        float(decision["predicted_fill"])
        for decision in decisions
        if decision.get("predicted_fill") is not None
    ]

    times_below_threshold = [
        float(decision["remaining_time_minutes"])
        for decision in decisions
        if decision.get("remaining_time_minutes") is not None
        and float(decision.get("current_fill", 0.0)) < threshold
    ]

    already_at_threshold = sum(
        1 for value in current_levels if value >= threshold
    )
    average_current = float(np.mean(current_levels))
    average_predicted = (
        float(np.mean(predicted_levels))
        if predicted_levels
        else None
    )
    average_remaining = (
        f"{np.mean(times_below_threshold):.1f} min"
        if times_below_threshold
        else "N/A"
    )

    metric_columns = st.columns(4)
    metric_columns[0].metric("Current fill", f"{average_current:.1f}%")
    metric_columns[1].metric(
        "Forecast +10 min",
        f"{average_predicted:.1f}%"
        if average_predicted is not None
        else "N/A",
    )
    metric_columns[2].metric("Time to 85%", average_remaining)
    metric_columns[3].metric(
        "Already at 85%+",
        f"{already_at_threshold}/{len(decisions)}",
    )

    st.caption(
        "Forecasts use a linear model trained on simulated readings over "
        "30 minutes. Estimated times to 85% are extrapolations."
    )
    st.markdown("---")

    column_a, column_b = st.columns(2)

    with column_a:
        st.subheader("Current vs. Predicted Fill (+10 min)")
        figure, axis = plt.subplots(figsize=(6.5, 4))
        figure.patch.set_facecolor("#FFFFFF")
        axis.set_facecolor("#FFFFFF")

        positions = np.arange(len(decisions))
        bar_width = 0.35

        current_values = [
            float(decision.get("current_fill", 0.0))
            for decision in decisions
        ]
        predicted_values = [
            (
                float(decision["predicted_fill"])
                if decision.get("predicted_fill") is not None
                else np.nan
            )
            for decision in decisions
        ]

        current_bars = axis.bar(
            positions - bar_width / 2,
            current_values,
            bar_width,
            label="Current",
            color="#3B82F6",
        )
        predicted_bars = axis.bar(
            positions + bar_width / 2,
            predicted_values,
            bar_width,
            label="Forecast +10 min",
            color="#F59E0B",
        )

        for bar in list(current_bars) + list(predicted_bars):
            height = bar.get_height()
            if np.isfinite(height):
                axis.text(
                    bar.get_x() + bar.get_width() / 2,
                    height + 1.5,
                    f"{height:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color="#0F172A",
                )

        axis.set_xticks(positions)
        axis.set_xticklabels(
            [decision.get("bin_id", "Unknown") for decision in decisions],
            rotation=30,
            color="#1E293B",
        )
        axis.set_ylim(0, 115)
        axis.set_ylabel("Fill (%)", color="#1E293B")
        axis.axhline(
            threshold,
            color="red",
            linestyle="--",
            label=f"Threshold ({threshold}%)",
        )
        axis.legend(fontsize=8, loc="upper right")
        axis.grid(axis="y", linestyle="--", alpha=0.3)
        plt.tight_layout()
        st.pyplot(figure)
        plt.close(figure)

    with column_b:
        st.subheader("Illustrative Projection — Next 30 Minutes")
        st.caption(
            "Illustration using the reported simulated-data slope; "
            "not a live sensor trajectory."
        )

        figure, axis = plt.subplots(figsize=(6.5, 4))
        figure.patch.set_facecolor("#FFFFFF")
        axis.set_facecolor("#FFFFFF")

        minutes_ahead = np.linspace(0, 30, 31)

        for decision in decisions:
            current_fill = float(decision.get("current_fill", 0.0))
            projected = np.minimum(
                100,
                current_fill + slope * minutes_ahead,
            )
            axis.plot(
                minutes_ahead,
                projected,
                linewidth=1.8,
                label=decision.get("bin_id", "Unknown"),
            )

        axis.axhline(
            threshold,
            color="red",
            linestyle="--",
            linewidth=1.3,
            label=f"Threshold ({threshold}%)",
        )
        axis.set_xlabel("Minutes from now", color="#1E293B")
        axis.set_ylabel("Illustrative fill (%)", color="#1E293B")
        axis.set_ylim(0, 105)
        axis.legend(fontsize=7, ncol=2, loc="lower right")
        axis.grid(linestyle="--", alpha=0.3)
        plt.tight_layout()
        st.pyplot(figure)
        plt.close(figure)

    st.markdown("---")
    st.subheader("Bin Prediction Details")

    def format_remaining_time(decision):
        remaining = decision.get("remaining_time_minutes")
        current_fill = float(decision.get("current_fill", 0.0))

        if remaining is None:
            return "Unavailable"
        if current_fill >= threshold or float(remaining) <= 0:
            return f"Already at {threshold}%+"
        return f"{float(remaining):.1f} min"

    prediction_table = [
        {
            "Bin ID": decision.get("bin_id", "Unknown"),
            "Current fill": f"{float(decision.get('current_fill', 0.0)):.1f}%",
            "Predicted (+10 min)": (
                f"{float(decision['predicted_fill']):.1f}%"
                if decision.get("predicted_fill") is not None
                else "N/A"
            ),
            "Estimated time to 85%": format_remaining_time(decision),
            "Tree signal": (
                "Collect"
                if int(decision.get("tree_prediction", 0)) == 1
                else "No collection"
            ),
            "Regression signal": (
                "Collect"
                if decision.get("regression_prediction", False)
                else "No collection"
            ),
            "Signals disagree": (
                "Yes"
                if decision.get("prediction_conflict", False)
                else "No"
            ),
        }
        for decision in decisions
    ]

    st.dataframe(
        pd.DataFrame(prediction_table),
        use_container_width=True,
        hide_index=True,
    )


# =================================================
# 3. OPTICAL SORTING
# =================================================
elif page == "📷 Optical Sorting (Vision CNN)":
    st.title("Vision Agent — Optical Waste Sorting")
    st.caption(
        "ResNet18 classification into battery, glass, metal, organic, "
        "paper, and plastic."
    )

    uploaded_file = st.file_uploader(
        "Upload a waste photograph",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file).convert("RGB")
        except Exception as exc:
            st.error(f"Could not open the uploaded image: {exc}")
            st.stop()

        image_column, result_column = st.columns([1, 1])

        with image_column:
            st.image(
                image,
                caption="Uploaded waste photograph",
                use_container_width=True,
            )

        with result_column:
            visual_adapter = getattr(coordinator, "visual_adapter", None)

            if visual_adapter is None:
                st.error(
                    "The Vision Agent model is unavailable. "
                    "No classification was produced."
                )
            else:
                try:
                    # The Vision Agent accepts a PIL image in this project.
                    visual_result = coordinator.analyze_visual(
                        {"image": image}
                    )

                    waste_type = visual_result.get(
                        "waste_type",
                        "unknown",
                    )
                    confidence = visual_result.get("confidence")
                    hazard = bool(
                        visual_result.get("hazard_detected", False)
                    )
                    needs_review = bool(
                        visual_result.get("needs_review", False)
                    )

                    st.subheader("Classification result")
                    st.metric(
                        "Predicted category",
                        str(waste_type).capitalize(),
                    )

                    if confidence is not None:
                        st.metric(
                            "Model confidence",
                            f"{float(confidence) * 100:.1f}%",
                        )
                    else:
                        st.metric("Model confidence", "Unavailable")

                    if hazard:
                        st.error(
                            "Battery class detected. The application "
                            "flags this class for safety review."
                        )
                    elif needs_review:
                        st.warning(
                            "The result is uncertain and should be reviewed."
                        )
                    else:
                        st.success("Classification completed.")

                except Exception as exc:
                    st.error(f"Vision inference failed: {exc}")


# =================================================
# 4. DECISIONS AND LLM STATUS
# =================================================
elif page == "🧠 Decisions & LLM Status":
    st.title("Decision Agent — Collection Priorities")
    st.caption(
        "Displayed decisions are produced by the deterministic Coordinator "
        "workflow using demonstration records."
    )

    if not decisions:
        st.info("The Coordinator returned no bin decisions.")
    else:
        critical_count = sum(
            1 for decision in decisions
            if decision.get("priority") == "CRITICAL"
        )
        high_count = sum(
            1 for decision in decisions
            if decision.get("priority") == "HIGH"
        )
        collect_count = sum(
            1 for decision in decisions
            if decision.get("collection_required", False)
        )

        decision_metrics = st.columns(3)
        decision_metrics[0].metric("Critical", critical_count)
        decision_metrics[1].metric("High", high_count)
        decision_metrics[2].metric("Collection required", collect_count)

        st.subheader("Decision results")
        decision_table = [
            {
                "Bin ID": decision.get("bin_id", "Unknown"),
                "Waste type": str(
                    decision.get("waste_type", "unknown")
                ).capitalize(),
                "Current fill": (
                    f"{float(decision.get('current_fill', 0.0)):.1f}%"
                ),
                "Priority": decision.get("priority", "LOW"),
                "Action": decision.get("action", "MONITOR"),
                "Collection required": (
                    "Yes"
                    if decision.get("collection_required", False)
                    else "No"
                ),
                "Reason": decision.get("reason", ""),
            }
            for decision in decisions
        ]

        st.dataframe(
            pd.DataFrame(decision_table),
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("Operational summary")
        critical_bins = [
            decision.get("bin_id", "Unknown")
            for decision in decisions
            if decision.get("priority") == "CRITICAL"
        ]
        if critical_bins:
            st.error(
                "Critical-priority bins: "
                + ", ".join(critical_bins)
            )
        else:
            st.success("No critical-priority bins were identified.")

        selected_bins = [
            decision.get("bin_id", "Unknown")
            for decision in decisions
            if decision.get("collection_required", False)
        ]
        st.write(
            "**Bins selected for collection:** "
            + (", ".join(selected_bins) if selected_bins else "None")
        )

    st.markdown("---")
    st.subheader("LLM integration status")

    st.info(
        "The reviewed Coordinator uses the deterministic Decision Agent. "
        "The Groq-based LLM decision implementation was tested separately, "
        "but it is not shown as part of the deployed end-to-end workflow. "
        "The summary above is generated from the actual returned decisions; "
        "it is not presented as an LLM response."
    )

    llm_outputs = [
        decision.get("llm_explanation")
        for decision in decisions
        if decision.get("llm_explanation")
    ]
    if llm_outputs:
        st.subheader("LLM output returned by the current pipeline")
        for output in llm_outputs:
            st.write(output)


# =================================================
# 5. ROUTE OPTIMIZATION
# =================================================
elif page == "🚚 Route Optimization (2-Opt)":
    st.title("Route Optimization — Nearest Neighbour + 2-opt")
    st.caption(
        "Route locations in this demonstration are simulated. Distances "
        "are Haversine distances, not road-network distances."
    )

    route_summary = build_route_summary(
        route_info=route_info,
        decisions=decisions,
        coordinator=coordinator,
    )
    stops = route_summary["stops"]

    if not stops:
        st.info("No bins currently require collection.")
        st.write(
            route_info.get(
                "message",
                "The route optimizer returned no collection stops.",
            )
        )
    else:
        st.caption(
            "Total route distance includes the trip from the Starting Depot, "
            "all collection stops, and the return to the depot."
        )

        first_row = st.columns(2)
        first_row[0].metric(
            "Initial Nearest Neighbour route (round trip)",
            f"{route_summary['baseline_distance']:.3f} km",
        )
        first_row[1].metric(
            "Optimized total route (round trip)",
            f"{route_summary['total_distance']:.3f} km",
        )

        second_row = st.columns(3)
        if route_summary["saved_distance"] >= 0:
            second_row[0].metric(
                "Distance saved",
                f"{route_summary['saved_distance']:.3f} km",
                delta=f"{route_summary['improvement_percent']:.2f}%",
            )
        else:
            second_row[0].metric(
                "Distance above baseline",
                f"{abs(route_summary['saved_distance']):.3f} km",
                delta=f"{route_summary['improvement_percent']:.2f}%",
                delta_color="inverse",
            )

        second_row[1].metric(
            "Final return leg",
            f"{route_summary['return_distance']:.3f} km",
        )
        second_row[2].metric("Collection stops", len(stops))

        if route_summary["improved"]:
            st.success(
                "2-opt improved the initial Nearest Neighbour route by "
                f"{route_summary['saved_distance']:.3f} km "
                f"({route_summary['improvement_percent']:.2f}%)."
            )
        else:
            st.info(
                "2-opt found no strict improvement to the initial route."
            )

        st.caption(
            "Accepted 2-opt improvement rounds: "
            f"{route_summary['iterations']}. "
            "This count is the number of accepted improvement rounds, "
            "not the number of candidate routes evaluated."
        )

        initial_order = (
            ["Starting Depot"]
            + route_summary["initial_ids"]
            + ["Return to Starting Depot"]
        )
        optimized_order = (
            ["Starting Depot"]
            + route_summary["optimized_ids"]
            + ["Return to Starting Depot"]
        )

        st.subheader("Route order comparison")
        initial_column, optimized_column = st.columns(2)

        with initial_column:
            st.markdown("**Initial route — Nearest Neighbour**")
            st.code(" → ".join(initial_order), language=None)

        with optimized_column:
            st.markdown("**Final route — after 2-opt**")
            st.code(" → ".join(optimized_order), language=None)

        st.subheader("Optimized stop details")
        stop_table = pd.DataFrame([
            {
                "Stop": index,
                "Bin ID": stop.get("bin_id", "Unknown"),
                "Priority": stop.get("priority", "LOW"),
                "Action": stop.get("action", "COLLECT"),
                "Leg from previous point (km)": (
                    f"{float(stop.get('distance_from_previous_km', 0.0)):.3f}"
                ),
            }
            for index, stop in enumerate(stops, start=1)
        ])

        st.dataframe(
            stop_table,
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("---")
        st.subheader("Vehicle Route Simulation (OpenStreetMap)")
        st.caption(
            "The map uses simulated bin coordinates on an OpenStreetMap "
            "basemap. Lines are straight Haversine segments; they do not "
            "follow roads and do not represent live GPS tracking."
        )

        render_route_map(route_summary)
