"""Streamlit interface for the SmartWaste AI demonstration."""

import sys
from html import escape
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

try:
    import folium
    from streamlit_folium import st_folium
except ImportError:
    folium = None
    st_folium = None


# Add the project root to Python's import path.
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
# Styling
# ---------------------------------------------------------------------
st.markdown(
    """
    <style>
        header[data-testid="stHeader"] {
            background: transparent !important;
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

        [data-testid="stDataFrame"] {
            background: #FFFFFF !important;
        }

        section[data-testid="stSidebar"] {
            background-color: #0F172A !important;
        }

        section[data-testid="stSidebar"] * {
            color: #F8FAFC !important;
        }

        .status-card {
            border: 1px solid;
            border-radius: 10px;
            padding: 14px 18px;
            margin: 8px 0 14px 0;
            line-height: 1.55;
            font-weight: 600;
        }
        section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {
    color: #CBD5E1 !important;
    opacity: 1 !important;
}

section[data-testid="stSidebar"] .stButton > button {
    background-color: #1E293B !important;
    color: #F8FAFC !important;
    border: 1px solid #64748B !important;
    opacity: 1 !important;
}

section[data-testid="stSidebar"] .stButton > button *,
section[data-testid="stSidebar"] .stButton > button p {
    color: #F8FAFC !important;
    opacity: 1 !important;
}

section[data-testid="stSidebar"] .stButton > button:hover {
    background-color: #334155 !important;
    border-color: #94A3B8 !important;
}
    </style>
    """,
    unsafe_allow_html=True,
)


def show_status_card(message, kind="info"):
    """Display a readable status card with explicit foreground colours."""
    colours = {
        "critical": ("#FEF2F2", "#991B1B", "#FCA5A5"),
        "success": ("#ECFDF5", "#065F46", "#6EE7B7"),
        "info": ("#EFF6FF", "#1E3A8A", "#93C5FD"),
    }
    background, foreground, border = colours.get(kind, colours["info"])

    st.markdown(
        f"""
        <div class="status-card"
             style="background:{background};color:{foreground};
                    border-color:{border};">
            {escape(str(message))}
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------
# Cached resources and simulated records
# ---------------------------------------------------------------------
@st.cache_resource
def get_system_coordinator():
    """Load the Coordinator and its models once per Streamlit session."""
    return Coordinator()


@st.cache_resource
def get_regression_slope():
    """Return the regression slope in percentage points per minute."""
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

        index = feature_names.index("minutes")
        return float(model.coef_[index])
    except Exception:
        # Reported simulated-data fit.
        return 2.12


@st.cache_data
def get_fleet_full_data():
    """Return illustrative bin records; these are not live measurements."""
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
    """Support route-module attribute names used by project versions."""
    return (
        getattr(coordinator, "routing_agent", None)
        or getattr(coordinator, "route_optimizer", None)
    )


def build_route_summary(route_info, decisions, coordinator):
    """Normalize route fields for display."""
    if not isinstance(route_info, dict):
        route_info = {}

    decisions = decisions or []
    stops = route_info.get("route", []) or []
    optimizer = get_route_optimizer(coordinator)

    depot = getattr(
        optimizer,
        "depot",
        {"latitude": 36.7500, "longitude": 3.0500},
    )
    depot_lat = float(depot.get("latitude", 36.7500))
    depot_lon = float(depot.get("longitude", 3.0500))

    collection_bins = [
        dict(decision)
        for decision in decisions
        if decision.get("collection_required", False)
    ]

    initial_ids = route_info.get("initial_route_bin_ids")
    initial_route_objects = None

    # Reconstruct the Nearest Neighbour route if the route result does not
    # include its stop order.
    if initial_ids is None and optimizer is not None:
        generate_initial_route = getattr(
            optimizer,
            "generate_initial_route",
            None,
        )
        if callable(generate_initial_route):
            try:
                initial_route_objects = generate_initial_route(collection_bins)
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

    total_value = route_info.get("total_distance_km")
    if total_value is None and optimizer is not None:
        calculate_route_distance = getattr(
            optimizer,
            "calculate_route_distance",
            None,
        )
        if callable(calculate_route_distance):
            total_value = calculate_route_distance(stops)

    total_distance = float(total_value or 0.0)

    baseline_value = route_info.get("baseline_distance_km")
    if baseline_value is None and initial_route_objects is not None:
        calculate_route_distance = getattr(
            optimizer,
            "calculate_route_distance",
            None,
        )
        if callable(calculate_route_distance):
            baseline_value = calculate_route_distance(initial_route_objects)

    baseline_distance = float(
        baseline_value if baseline_value is not None else total_distance
    )

    return_value = route_info.get("return_distance_km")
    if return_value is None and stops and optimizer is not None:
        calculate_distance = getattr(optimizer, "calculate_distance", None)
        if callable(calculate_distance):
            try:
                last_stop = stops[-1]
                return_value = calculate_distance(
                    float(last_stop["latitude"]),
                    float(last_stop["longitude"]),
                    depot_lat,
                    depot_lon,
                )
            except (KeyError, TypeError, ValueError):
                return_value = 0.0

    return_distance = float(return_value or 0.0)

    saved_value = route_info.get("distance_saved_km")
    saved_distance = float(
        saved_value
        if saved_value is not None
        else baseline_distance - total_distance
    )

    percent_value = route_info.get("improvement_percent")
    improvement_percent = float(
        percent_value
        if percent_value is not None
        else (
            saved_distance / baseline_distance * 100.0
            if baseline_distance > 0.0
            else 0.0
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
        "iterations": int(route_info.get("optimization_iterations", 0)),
        "improved": bool(
            route_info.get(
                "optimization_improved",
                saved_distance > 1e-9,
            )
        ),
        "depot_latitude": depot_lat,
        "depot_longitude": depot_lon,
    }


def render_route_map(route_summary):
    """Display a simulated Haversine route on an OpenStreetMap basemap."""
    if folium is None or st_folium is None:
        st.warning(
            "The map packages are unavailable. Install folium and "
            "streamlit-folium to display this map."
        )
        return

    stops = route_summary.get("stops", [])
    if not stops:
        st.info("No bins currently require collection.")
        return

    depot = (
        route_summary["depot_latitude"],
        route_summary["depot_longitude"],
    )

    try:
        stop_points = [
            (float(stop["latitude"]), float(stop["longitude"]))
            for stop in stops
        ]
    except (KeyError, TypeError, ValueError) as exc:
        st.error(f"Cannot display the route map: {exc}")
        return

    route_points = [depot] + stop_points + [depot]

    route_map = folium.Map(
        location=depot,
        zoom_start=14,
        tiles="OpenStreetMap",
        control_scale=True,
    )

    for index in range(len(route_points) - 1):
        is_return_leg = index == len(route_points) - 2

        line_options = {
            "color": "#DC2626" if is_return_leg else "#2563EB",
            "weight": 5,
            "opacity": 0.88,
            "tooltip": (
                "Return leg to Starting Depot"
                if is_return_leg
                else f"Route leg {index + 1}"
            ),
        }
        if is_return_leg:
            line_options["dash_array"] = "8, 8"

        folium.PolyLine(
            [route_points[index], route_points[index + 1]],
            **line_options,
        ).add_to(route_map)

    folium.Marker(
        location=depot,
        tooltip="Starting Depot / Return Depot",
        popup=(
            "<b>Starting Depot</b><br>"
            "The route starts here and returns here at the end."
        ),
        icon=folium.Icon(
            color="red",
            icon="home",
            prefix="fa",
        ),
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


def show_route_sequence(title, bin_ids):
    """Display each route stop on a separate line."""
    st.markdown(f"**{title}**")

    with st.container(border=True):
        st.markdown("🏁 **Starting Depot**")

        if bin_ids:
            for number, bin_id in enumerate(bin_ids, start=1):
                st.write(f"{number}. {bin_id}")
        else:
            st.write("No collection stops.")

        st.markdown("↩️ **Return to Starting Depot**")


# ---------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------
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


# ---------------------------------------------------------------------
# Run the Coordinator
# ---------------------------------------------------------------------
try:
    coordinator = get_system_coordinator()

    if "pipeline_results" not in st.session_state:
        with st.spinner("Running the demonstration pipeline..."):
            st.session_state["pipeline_results"] = coordinator.run(
                get_fleet_full_data()
            )

    pipeline_results = st.session_state["pipeline_results"]
    decisions = pipeline_results.get("decisions", [])
    route_info = pipeline_results.get("route", {}) or {}
    pipeline_errors = pipeline_results.get("errors", [])

except Exception as exc:
    st.error(f"Could not run the demonstration pipeline: {exc}")
    st.stop()

if pipeline_errors:
    with st.expander("Pipeline warnings"):
        st.dataframe(
            pd.DataFrame(pipeline_errors),
            use_container_width=True,
            hide_index=True,
        )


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
        decision.get("priority") == "CRITICAL"
        for decision in decisions
    )
    collection_count = sum(
        decision.get("collection_required", False)
        for decision in decisions
    )
    average_fill = float(np.mean([
        float(decision.get("current_fill", 0.0))
        for decision in decisions
    ]))

    columns = st.columns(4)
    columns[0].metric("Total bins", total_bins)
    columns[1].metric(
        "Critical bins",
        critical_count,
        delta=f"{critical_count} urgent",
        delta_color="inverse",
    )
    columns[2].metric("To collect", collection_count)
    columns[3].metric("Average fill", f"{average_fill:.1f}%")

    st.markdown("---")
    left_column, right_column = st.columns(2)

    with left_column:
        st.subheader("Current Fill Levels (%)")
        figure, axis = plt.subplots(figsize=(6, 3.8))
        figure.patch.set_facecolor("#FFFFFF")
        axis.set_facecolor("#FFFFFF")

        bin_ids = [
            decision.get("bin_id", "Unknown")
            for decision in decisions
        ]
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

    with right_column:
        st.subheader("Priority Distribution")
        figure, axis = plt.subplots(figsize=(6, 3.8))
        figure.patch.set_facecolor("#FFFFFF")
        axis.set_facecolor("#FFFFFF")

        counts = (
            pd.Series([
                decision.get("priority", "LOW")
                for decision in decisions
            ])
            .value_counts()
            .reindex(
                ["CRITICAL", "HIGH", "MEDIUM", "LOW"],
                fill_value=0,
            )
        )

        bars = axis.bar(
            counts.index,
            counts.values,
            color=["#EF4444", "#F59E0B", "#3B82F6", "#10B981"],
            width=0.55,
        )
        axis.set_ylabel("Number of bins", color="#1E293B")
        axis.set_ylim(0, max(int(counts.max()) + 2, 2))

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

    overview = [
        {
            "Bin ID": decision.get("bin_id", "Unknown"),
            "Waste type": str(
                decision.get("waste_type", "unknown")
            ).capitalize(),
            "Current fill": (
                f"{float(decision.get('current_fill', 0.0)):.1f}%"
            ),
            "Priority": decision.get("priority", "LOW"),
            "Recommended action": decision.get("action", "MONITOR"),
            "Hazard": (
                "Yes" if decision.get("hazard_detected", False) else "No"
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
        pd.DataFrame(overview),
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
        f"Fill forecast and estimated time to the {threshold}% collection "
        f"threshold. Simulated-data slope: "
        f"{slope:.2f} percentage points/minute."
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
    remaining_times = [
        float(decision["remaining_time_minutes"])
        for decision in decisions
        if decision.get("remaining_time_minutes") is not None
        and float(decision.get("current_fill", 0.0)) < threshold
    ]

    already_at_threshold = sum(
        value >= threshold for value in current_levels
    )
    mean_current = float(np.mean(current_levels))
    mean_predicted = (
        float(np.mean(predicted_levels))
        if predicted_levels
        else None
    )
    mean_remaining = (
        f"{np.mean(remaining_times):.1f} min"
        if remaining_times
        else "N/A"
    )

    columns = st.columns(4)
    columns[0].metric("Current fill", f"{mean_current:.1f}%")
    columns[1].metric(
        "Forecast +10 min",
        f"{mean_predicted:.1f}%"
        if mean_predicted is not None
        else "N/A",
    )
    columns[2].metric("Time to 85%", mean_remaining)
    columns[3].metric(
        "Already at 85%+",
        f"{already_at_threshold}/{len(decisions)}",
    )

    st.caption(
        "The regression was evaluated on simulated readings covering "
        "30 minutes. Forecasts beyond the observed range are extrapolations."
    )
    st.markdown("---")

    left_column, right_column = st.columns(2)

    with left_column:
        st.subheader("Current vs. Predicted Fill (+10 min)")
        figure, axis = plt.subplots(figsize=(6.5, 4))
        figure.patch.set_facecolor("#FFFFFF")
        axis.set_facecolor("#FFFFFF")

        positions = np.arange(len(decisions))
        width = 0.35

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
            positions - width / 2,
            current_values,
            width,
            label="Current",
            color="#3B82F6",
        )
        forecast_bars = axis.bar(
            positions + width / 2,
            predicted_values,
            width,
            label="Forecast +10 min",
            color="#F59E0B",
        )

        for bar in list(current_bars) + list(forecast_bars):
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
            [item.get("bin_id", "Unknown") for item in decisions],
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

    with right_column:
        st.subheader("Illustrative Projection — Next 30 Minutes")
        st.caption(
            "Uses the simulated-data slope; this is not a live sensor trajectory."
        )

        figure, axis = plt.subplots(figsize=(6.5, 4))
        figure.patch.set_facecolor("#FFFFFF")
        axis.set_facecolor("#FFFFFF")

        minutes_ahead = np.linspace(0, 30, 31)

        for decision in decisions:
            current_fill = float(decision.get("current_fill", 0.0))
            projected_fill = np.minimum(
                100,
                current_fill + slope * minutes_ahead,
            )
            axis.plot(
                minutes_ahead,
                projected_fill,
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

    prediction_rows = [
        {
            "Bin ID": decision.get("bin_id", "Unknown"),
            "Current fill": (
                f"{float(decision.get('current_fill', 0.0)):.1f}%"
            ),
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
        pd.DataFrame(prediction_rows),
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
            if getattr(coordinator, "visual_adapter", None) is None:
                st.error(
                    "The Vision Agent model is unavailable. "
                    "No classification was produced."
                )
            else:
                try:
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

                    if confidence is None:
                        st.metric("Model confidence", "Unavailable")
                    else:
                        st.metric(
                            "Model confidence",
                            f"{float(confidence) * 100:.1f}%",
                        )

                    if hazard:
                        st.warning(
                            "Battery class detected. Flagged for safety review."
                        )
                    elif needs_review:
                        st.warning(
                            "The prediction is uncertain and should be reviewed."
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
        "The deployed Coordinator uses deterministic decisions "
        "with demonstration records."
    )

    if not decisions:
        st.info("The Coordinator returned no bin decisions.")
    else:
        critical_bins = [
            item.get("bin_id", "Unknown")
            for item in decisions
            if item.get("priority") == "CRITICAL"
        ]
        selected_bins = [
            item.get("bin_id", "Unknown")
            for item in decisions
            if item.get("collection_required", False)
        ]

        if critical_bins:
            show_status_card(
                "Critical-priority bins: " + ", ".join(critical_bins),
                "critical",
            )
        else:
            show_status_card(
                "No critical-priority bins were identified.",
                "success",
            )

        metrics = st.columns(3)
        metrics[0].metric(
            "Critical bins",
            sum(
                item.get("priority") == "CRITICAL"
                for item in decisions
            ),
        )
        metrics[1].metric(
            "High-priority bins",
            sum(
                item.get("priority") == "HIGH"
                for item in decisions
            ),
        )
        metrics[2].metric("Selected for collection", len(selected_bins))

        st.subheader("Decision results")

        decision_rows = [
            {
                "Bin ID": item.get("bin_id", "Unknown"),
                "Waste type": str(
                    item.get("waste_type", "unknown")
                ).capitalize(),
                "Fill": f"{float(item.get('current_fill', 0.0)):.1f}%",
                "Priority": item.get("priority", "LOW"),
                "Action": item.get("action", "MONITOR"),
                "Collect": (
                    "Yes"
                    if item.get("collection_required", False)
                    else "No"
                ),
            }
            for item in decisions
        ]

        st.dataframe(
            pd.DataFrame(decision_rows),
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("Decision evidence by bin")

        for item in decisions:
            bin_id = item.get("bin_id", "Unknown")
            priority = item.get("priority", "LOW")
            action = item.get("action", "MONITOR")

            with st.expander(f"{bin_id} — {priority} — {action}"):
                left, right = st.columns(2)

                with left:
                    st.write(
                        "**Current fill:** "
                        f"{float(item.get('current_fill', 0.0)):.1f}%"
                    )

                    predicted = item.get("predicted_fill")
                    if predicted is None:
                        st.write("**Predicted fill:** unavailable")
                    else:
                        st.write(
                            f"**Predicted fill:** {float(predicted):.1f}%"
                        )

                    st.write(
                        "**Waste type:** "
                        f"{str(item.get('waste_type', 'unknown')).capitalize()}"
                    )

                with right:
                    st.write(
                        "**Decision Tree:** "
                        f"{'Collect' if item.get('tree_prediction') == 1 else 'No collection'}"
                    )
                    st.write(
                        "**Regression:** "
                        f"{'Collect' if item.get('regression_prediction') else 'No collection'}"
                    )
                    st.write(
                        "**Signals disagree:** "
                        f"{'Yes' if item.get('prediction_conflict') else 'No'}"
                    )
                    st.write(
                        "**Hazard:** "
                        f"{'Detected' if item.get('hazard_detected') else 'Not detected'}"
                    )
                    st.write(
                        "**Overflow:** "
                        f"{'Detected' if item.get('overflow_detected') else 'Not detected'}"
                    )

                st.write(
                    "**Decision reason:**",
                    item.get("reason", "Not provided"),
                )

                explanation = item.get("llm_explanation")
                if explanation:
                    st.markdown("**LLM explanation (advisory):**")
                    st.write(explanation)

    st.markdown("---")
    st.subheader("LLM integration status")
    show_status_card(
        "The reviewed Coordinator uses the deterministic Decision Agent. "
        "The Groq-based LLM decision module was tested separately; it is "
        "not shown as part of the deployed end-to-end workflow.",
        "info",
    )


# =================================================
# 5. ROUTE OPTIMIZATION
# =================================================
elif page == "🚚 Route Optimization (2-Opt)":
    st.title("Route Optimization — Nearest Neighbour + 2-opt")
    st.caption(
        "Route locations in this demonstration are simulated. Distances "
        "use the Haversine formula, not road-network distances."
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
            "Round-trip distance includes travel from the Starting Depot, "
            "all collection stops, and the return to the depot."
        )

        first_row = st.columns(2)
        first_row[0].metric(
            "Initial Nearest Neighbour route",
            f"{route_summary['baseline_distance']:.3f} km",
        )
        first_row[1].metric(
            "Optimized total route",
            f"{route_summary['total_distance']:.3f} km",
        )

        second_row = st.columns(3)
        second_row[0].metric(
            "Distance saved",
            f"{route_summary['saved_distance']:.3f} km",
            delta=f"{route_summary['improvement_percent']:.2f}%",
        )
        second_row[1].metric(
            "Final return leg",
            f"{route_summary['return_distance']:.3f} km",
        )
        second_row[2].metric("Collection stops", len(stops))

        if route_summary["improved"]:
            show_status_card(
                "2-opt improved the initial route by "
                f"{route_summary['saved_distance']:.3f} km "
                f"({route_summary['improvement_percent']:.2f}%).",
                "success",
            )
        else:
            show_status_card(
                "2-opt found no strict improvement to the initial route.",
                "info",
            )

        st.caption(
            "Accepted 2-opt improvement rounds: "
            f"{route_summary['iterations']}. This counts accepted "
            "improvement rounds, not candidate routes checked."
        )

        st.subheader("Route order comparison")
        initial_column, optimized_column = st.columns(2)

        with initial_column:
            show_route_sequence(
                "Initial route — Nearest Neighbour",
                route_summary["initial_ids"],
            )

        with optimized_column:
            show_route_sequence(
                "Final route — after 2-opt",
                route_summary["optimized_ids"],
            )

        st.subheader("Optimized stop details")

        stop_rows = [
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
        ]

        st.dataframe(
            pd.DataFrame(stop_rows),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("---")
        st.subheader("Vehicle Route Simulation (OpenStreetMap)")
        st.caption(
            "Coordinates are simulated. Map lines are straight Haversine "
            "segments; they do not follow roads and are not live GPS tracks."
        )

        render_route_map(route_summary)

        st.markdown(
            "**Map legend:** red marker = depot; red stop = critical; "
            "orange stop = high; blue stop = medium; green stop = low. "
            "The dashed red line indicates the return to the depot."
        )
