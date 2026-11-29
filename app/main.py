"""SmartWaste AI: Streamlit interface for the urban waste collection system."""

import os
import sys
from pathlib import Path

import folium
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from streamlit_folium import st_folium


BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from integration.coordinator import Coordinator
from integration.llm_explainer import generate_briefing


THRESHOLD = 85
DEFAULT_DEPOT = (36.7500, 3.0500)
PRIORITY_COLOURS = {
    "CRITICAL": "#DC2626",
    "HIGH": "#F59E0B",
    "MEDIUM": "#2563EB",
    "LOW": "#10B981",
}
PAGES = [
    "📊 Dashboard",
    "📈 Fill Forecast (Linear Regression)",
    "📷 Optical Sorting (Vision CNN)",
    "🧠 Decisions & Operator Briefing",
    "🚚 Route Optimization (2-opt)",
]


st.set_page_config(
    page_title="SmartWaste AI",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        header[data-testid="stHeader"] { display: none !important; }
        #MainMenu, footer { visibility: hidden !important; }
        .stApp, [data-testid="stMain"] {
            background-color: #F8FAFC !important;
            color: #1E293B !important;
        }
        [data-testid="stMetric"] {
            background: #FFFFFF !important;
            border: 1px solid #CBD5E1 !important;
            border-radius: 12px !important;
            padding: 12px 14px !important;
            box-shadow: 0 2px 4px rgba(0,0,0,0.03) !important;
        }
        [data-testid="stMetricValue"] * {
            color: #0F172A !important;
            font-weight: 800 !important;
        }
        section[data-testid="stSidebar"] { background-color: #0F172A !important; }
        section[data-testid="stSidebar"] * { color: #F8FAFC !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# Demonstration data
# ---------------------------------------------------------------------
def make_bin(bin_id, fill, prev_fill, minutes, start_fill, weight,
             energy, waste, confidence, lat, lon, overflow=False):
    """Build one container record in the format the Coordinator expects."""
    return {
        "bin_id": bin_id,
        "current": {
            "bin_id": bin_id,
            "fill_level": float(fill),
            "weight": float(weight),
            "energy_used": float(energy),
            "time_diff": 10,
            "minutes": minutes,
            "niveau_initial": float(start_fill),
        },
        "previous": {"fill_level": float(prev_fill), "weight": float(weight) - 2.0},
        # Demonstration values: the CNN is not run on these records.
        "visual": {"waste_type": waste, "confidence": confidence},
        "sensor": {"overflow_flag": overflow},
        "latitude": lat,
        "longitude": lon,
    }


@st.cache_data
def get_fleet_records():
    """Simulated fleet. Coordinates and readings are illustrative only."""
    return [
        make_bin("BIN_001", 92, 85, 30, 60, 35, 14, "plastic", 0.94, 36.7538, 3.0588),
        make_bin("BIN_002", 98, 90, 30, 70, 42, 18, "battery", 0.98, 36.7580, 3.0640,
                 overflow=True),
        make_bin("BIN_003", 35, 30, 0, 25, 12, 6, "paper", 0.96, 36.7450, 3.0380),
        make_bin("BIN_004", 86, 80, 30, 65, 38, 12, "organic", 0.99, 36.7620, 3.0510),
        make_bin("BIN_005", 68, 60, 20, 50, 22, 8, "glass", 0.91, 36.7490, 3.0410),
        make_bin("BIN_006", 89, 84, 30, 68, 36, 15, "metal", 0.93, 36.7510, 3.0480),
    ]


@st.cache_resource
def get_coordinator():
    return Coordinator()


@st.cache_resource
def get_regression_slope():
    """Slope of the trained regression on minutes, in percentage points/min."""
    try:
        import joblib

        model = joblib.load(
            BASE_DIR / "prediction_agent" / "models" / "modele_regression_lineaire.pkl"
        )
        names = list(getattr(model, "feature_names_in_", []))
        return float(model.coef_[names.index("minutes")])
    except Exception:
        return None


def observed_rate(record):
    """Fill rate from the last two readings, in percentage points per minute."""
    current = record["current"]
    previous = record["previous"]
    return (current["fill_level"] - previous["fill_level"]) / current["time_diff"]


def minutes_to_threshold(fill, rate):
    if fill >= THRESHOLD:
        return 0.0
    if rate is None or rate <= 0:
        return None
    return (THRESHOLD - fill) / rate


def fmt_minutes(value):
    if value is None:
        return "Not rising"
    if value == 0:
        return f"Already at {THRESHOLD}%+"
    return f"{value:.1f} min"


def hazard_source(decision):
    if decision.get("waste_type") == "battery":
        return "Vision (battery class)"
    if decision.get("overflow_detected"):
        return "Overflow sensor"
    if decision.get("hazard_detected"):
        return "Sensor"
    return "None"


def bar_figure(labels, values, colours, ylabel, ylim=None, threshold=None):
    figure, axis = plt.subplots(figsize=(6, 3.8))
    figure.patch.set_facecolor("#FFFFFF")
    axis.bar(labels, values, color=colours, width=0.55)
    axis.set_ylabel(ylabel)
    if ylim:
        axis.set_ylim(*ylim)
    if threshold is not None:
        axis.axhline(threshold, color="#EF4444", linestyle="--",
                     linewidth=1.4, label=f"Threshold ({threshold}%)")
        axis.legend(fontsize=8, loc="upper right")
    axis.grid(axis="y", linestyle="--", alpha=0.3)
    figure.tight_layout()
    return figure


def render_route_map(stops, depot):
    if not stops:
        st.info("No bins require collection.")
        return

    points = [depot] + [(s["latitude"], s["longitude"]) for s in stops] + [depot]
    route_map = folium.Map(location=depot, zoom_start=14,
                           tiles="OpenStreetMap", control_scale=True)

    for index in range(len(points) - 1):
        is_return = index == len(points) - 2
        folium.PolyLine(
            points[index:index + 2],
            color="#DC2626" if is_return else "#2563EB",
            weight=5,
            opacity=0.88,
            dash_array="8, 8" if is_return else None,
            tooltip="Return to depot" if is_return else f"Leg {index + 1}",
        ).add_to(route_map)

    folium.Marker(
        location=depot,
        tooltip="Depot (start and end)",
        popup="<b>Depot</b><br>The route starts and ends here.",
        icon=folium.Icon(color="red", icon="home", prefix="fa"),
    ).add_to(route_map)

    for index, stop in enumerate(stops, start=1):
        priority = str(stop.get("priority", "LOW")).upper()
        colour = PRIORITY_COLOURS.get(priority, "#2563EB")
        folium.CircleMarker(
            location=[stop["latitude"], stop["longitude"]],
            radius=9, color=colour, weight=2,
            fill=True, fill_color=colour, fill_opacity=0.9,
            tooltip=f"Stop {index}: {stop['bin_id']} ({priority})",
            popup=(f"<b>Stop {index}: {stop['bin_id']}</b><br>"
                   f"Priority: {priority}<br>Action: {stop.get('action', '')}"),
        ).add_to(route_map)

    route_map.fit_bounds(points)
    st_folium(route_map, width=None, height=520,
              returned_objects=[], key="route_map")


# ---------------------------------------------------------------------
# Sidebar and pipeline
# ---------------------------------------------------------------------
st.sidebar.title("♻️ SmartWaste AI")
st.sidebar.caption("Urban multi-agent waste collection")
st.sidebar.caption("Demonstration data. No live sensor feed.")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigation", PAGES)

if st.sidebar.button("Re-run demonstration"):
    for key in ("pipeline", "briefing"):
        st.session_state.pop(key, None)

try:
    coordinator = get_coordinator()
except Exception as exc:
    st.error(f"Could not load the agents: {exc}")
    st.stop()

if "pipeline" not in st.session_state:
    with st.spinner("Running the agents on the demonstration fleet..."):
        try:
            st.session_state["pipeline"] = coordinator.run(get_fleet_records())
        except Exception as exc:
            st.error(f"The pipeline failed: {exc}")
            st.stop()

pipeline = st.session_state["pipeline"]
decisions = pipeline["decisions"]
route_info = pipeline["route"]
records = {record["bin_id"]: record for record in get_fleet_records()}

optimizer = getattr(coordinator, "route_optimizer", None) or getattr(
    coordinator, "routing_agent", None)
depot = getattr(optimizer, "depot", None)
depot_point = (
    (depot["latitude"], depot["longitude"]) if depot else DEFAULT_DEPOT
)

if pipeline.get("errors"):
    st.warning(
        "Some containers could not be processed: "
        + ", ".join(e["bin_id"] for e in pipeline["errors"] if e.get("bin_id"))
    )


# ---------------------------------------------------------------------
# 1. Dashboard
# ---------------------------------------------------------------------
if page == PAGES[0]:
    st.title("Urban Waste Management Dashboard")
    st.caption(
        "Waste types and confidences on this page are fixed demonstration "
        "values. Use the Optical Sorting page for real CNN predictions."
    )

    if not decisions:
        st.warning("No decisions were produced.")
        st.stop()

    critical = sum(d["priority"] == "CRITICAL" for d in decisions)
    to_collect = sum(bool(d["collection_required"]) for d in decisions)
    average_fill = float(np.mean([d["current_fill"] for d in decisions]))

    cols = st.columns(5)
    cols[0].metric("Total bins", len(decisions))
    cols[1].metric("Critical bins", critical)
    cols[2].metric("To collect", to_collect)
    cols[3].metric("Need visual review", len(pipeline["needs_review"]))
    cols[4].metric("Average fill", f"{average_fill:.1f}%")

    st.markdown("---")
    left, right = st.columns(2)

    with left:
        st.subheader("Current fill levels (%)")
        fig = bar_figure(
            [d["bin_id"] for d in decisions],
            [d["current_fill"] for d in decisions],
            "#3B82F6", "Fill level (%)", ylim=(0, 110), threshold=THRESHOLD,
        )
        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.subheader("Priority distribution")
        counts = (
            pd.Series([d["priority"] for d in decisions])
            .value_counts()
            .reindex(["CRITICAL", "HIGH", "MEDIUM", "LOW"], fill_value=0)
        )
        fig = bar_figure(
            list(counts.index), list(counts.values),
            [PRIORITY_COLOURS[p] for p in counts.index],
            "Number of bins", ylim=(0, max(int(counts.max()) + 2, 2)),
        )
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("---")
    st.subheader("Fleet status")
    st.dataframe(
        pd.DataFrame([
            {
                "Bin": d["bin_id"],
                "Waste type": str(d["waste_type"]).capitalize(),
                "Current fill": f"{d['current_fill']:.1f}%",
                "Priority": d["priority"],
                "Action": d["action"],
                "Hazard source": hazard_source(d),
                "Collect": "Yes" if d["collection_required"] else "No",
                "Visual review": "Yes" if d.get("needs_review") else "No",
            }
            for d in decisions
        ]),
        use_container_width=True,
        hide_index=True,
    )


# ---------------------------------------------------------------------
# 2. Fill forecast
# ---------------------------------------------------------------------
elif page == PAGES[1]:
    slope = get_regression_slope()
    st.title("Prediction Agent: Fill Forecast")
    slope_text = f"{slope:.2f}" if slope is not None else "unavailable"
    st.caption(
        f"Regression slope on the training data: {slope_text} percentage "
        "points per minute. The observed rate uses each bin's last two readings."
    )

    rows = []
    for d in decisions:
        rate = observed_rate(records[d["bin_id"]])
        rows.append({
            "bin_id": d["bin_id"],
            "current": d["current_fill"],
            "forecast": d.get("predicted_fill"),
            "rate": rate,
            "regression_time": d.get("remaining_time_minutes"),
            "observed_time": minutes_to_threshold(d["current_fill"], rate),
            "tree": d.get("tree_prediction", 0),
            "regression": d.get("regression_prediction", False),
            "conflict": d.get("prediction_conflict", False),
        })

    forecasts = [r["forecast"] for r in rows if r["forecast"] is not None]
    cols = st.columns(4)
    cols[0].metric("Average current fill",
                   f"{np.mean([r['current'] for r in rows]):.1f}%")
    cols[1].metric("Average forecast (+10 min)",
                   f"{np.mean(forecasts):.1f}%" if forecasts else "N/A")
    cols[2].metric("Bins at 85%+ now",
                   f"{sum(r['current'] >= THRESHOLD for r in rows)}/{len(rows)}")
    cols[3].metric("Signals disagree",
                   sum(bool(r["conflict"]) for r in rows))

    st.markdown("---")
    left, right = st.columns(2)

    with left:
        st.subheader("Current vs forecast (+10 min)")
        positions = np.arange(len(rows))
        width = 0.38
        figure, axis = plt.subplots(figsize=(6.5, 4))
        figure.patch.set_facecolor("#FFFFFF")
        axis.bar(positions - width / 2, [r["current"] for r in rows],
                 width, label="Current", color="#3B82F6")
        axis.bar(positions + width / 2,
                 [r["forecast"] if r["forecast"] is not None else np.nan for r in rows],
                 width, label="Forecast +10 min", color="#F59E0B")
        axis.set_xticks(positions)
        axis.set_xticklabels([r["bin_id"] for r in rows], rotation=30)
        axis.set_ylim(0, 110)
        axis.set_ylabel("Fill (%)")
        axis.axhline(THRESHOLD, color="red", linestyle="--", label="Threshold (85%)")
        axis.legend(fontsize=8, loc="upper right")
        axis.grid(axis="y", linestyle="--", alpha=0.3)
        figure.tight_layout()
        st.pyplot(figure)
        plt.close(figure)

    with right:
        st.subheader("Projection from observed rates")
        st.caption("Each line extends the bin's own last-two-readings rate for 30 minutes.")
        figure, axis = plt.subplots(figsize=(6.5, 4))
        figure.patch.set_facecolor("#FFFFFF")
        minutes_ahead = np.linspace(0, 30, 31)
        for r in rows:
            projected = np.clip(r["current"] + r["rate"] * minutes_ahead, 0, 100)
            axis.plot(minutes_ahead, projected, linewidth=1.8, label=r["bin_id"])
        axis.axhline(THRESHOLD, color="red", linestyle="--", label="Threshold (85%)")
        axis.set_xlabel("Minutes from now")
        axis.set_ylabel("Projected fill (%)")
        axis.set_ylim(0, 105)
        axis.legend(fontsize=7, ncol=2, loc="lower right")
        axis.grid(linestyle="--", alpha=0.3)
        figure.tight_layout()
        st.pyplot(figure)
        plt.close(figure)

    st.markdown("---")
    st.subheader("Prediction details")
    st.dataframe(
        pd.DataFrame([
            {
                "Bin": r["bin_id"],
                "Current fill": f"{r['current']:.1f}%",
                "Forecast +10 min": (
                    f"{r['forecast']:.1f}%" if r["forecast"] is not None else "N/A"
                ),
                "Observed rate (%/min)": f"{r['rate']:.2f}",
                "Time to 85%, regression": fmt_minutes(
                    0.0 if r["current"] >= THRESHOLD else r["regression_time"]),
                "Time to 85%, observed rate": fmt_minutes(r["observed_time"]),
                "Tree signal": "Collect" if int(r["tree"]) == 1 else "No",
                "Regression signal": "Collect" if r["regression"] else "No",
                "Signals disagree": "Yes" if r["conflict"] else "No",
            }
            for r in rows
        ]),
        use_container_width=True,
        hide_index=True,
    )


# ---------------------------------------------------------------------
# 3. Optical sorting
# ---------------------------------------------------------------------
elif page == PAGES[2]:
    st.title("Vision Agent: Optical Waste Sorting")
    st.caption(
        "ResNet18 fine-tuned on six classes: battery, glass, metal, organic, "
        "paper and plastic. Predictions below 80% confidence are sent to review."
    )

    uploaded = st.file_uploader("Upload a waste photograph",
                                type=["jpg", "jpeg", "png"])

    if uploaded is not None:
        try:
            image = Image.open(uploaded).convert("RGB")
        except Exception as exc:
            st.error(f"Could not open the image: {exc}")
            st.stop()

        image_col, result_col = st.columns(2)
        with image_col:
            st.image(image, caption="Uploaded photograph", use_container_width=True)

        with result_col:
            if getattr(coordinator, "visual_adapter", None) is None:
                st.error("The vision model is not loaded, so no classification was made.")
            else:
                try:
                    result = coordinator.analyze_visual({"image": image})
                except Exception as exc:
                    st.error(f"Classification failed: {exc}")
                    st.stop()

                confidence = result.get("confidence")
                st.subheader("Result")
                st.metric("Predicted class", str(result["waste_type"]).capitalize())
                st.metric(
                    "Model confidence",
                    f"{confidence * 100:.1f}%" if confidence is not None else "N/A",
                )

                if result.get("hazard_detected"):
                    st.error(
                        "Battery detected. This container is set to CRITICAL "
                        "priority and needs immediate collection."
                    )
                elif result.get("needs_review"):
                    st.warning(
                        "Confidence is below 80%. A human should check this photograph."
                    )
                else:
                    st.success("Accepted automatically.")


# ---------------------------------------------------------------------
# 4. Decisions and operator briefing
# ---------------------------------------------------------------------
elif page == PAGES[3]:
    st.title("Decision Agent: Priorities and Briefing")
    st.caption(
        "Priorities come from deterministic rules. The language model below "
        "only explains them; it cannot change them."
    )

    if not decisions:
        st.info("No decisions were produced.")
        st.stop()

    cols = st.columns(3)
    cols[0].metric("Critical", sum(d["priority"] == "CRITICAL" for d in decisions))
    cols[1].metric("High", sum(d["priority"] == "HIGH" for d in decisions))
    cols[2].metric("Collection required", sum(bool(d["collection_required"]) for d in decisions))

    st.subheader("Decision table")
    st.dataframe(
        pd.DataFrame([
            {
                "Bin": d["bin_id"],
                "Waste type": str(d["waste_type"]).capitalize(),
                "Fill": f"{d['current_fill']:.1f}%",
                "Priority": d["priority"],
                "Action": d["action"],
                "Hazard source": hazard_source(d),
                "Reason": d["reason"],
            }
            for d in decisions
        ]),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("---")
    st.subheader("Operator briefing")

    if st.button("Generate briefing"):
        with st.spinner("Writing the briefing..."):
            text, source, note = generate_briefing(decisions, route_info)
        st.session_state["briefing"] = (text, source, note)

    if "briefing" in st.session_state:
        text, source, note = st.session_state["briefing"]
        if source == "llm":
            st.success("Written by LLaMA-3.3-70B (Groq) from the rule-based decisions.")
        else:
            st.info("Rule-based briefing (no language model output).")
        if note:
            st.caption(note)
        st.markdown(text)
    else:
        st.caption("Press the button to generate the briefing.")


# ---------------------------------------------------------------------
# 5. Route optimization
# ---------------------------------------------------------------------
elif page == PAGES[4]:
    st.title("Route Optimization: Nearest Neighbour + 2-opt")
    st.caption(
        "Route optimization is an algorithm, not an agent. Distances are "
        "straight-line Haversine distances between simulated coordinates."
    )

    stops = route_info.get("route", [])
    if not stops:
        st.info(route_info.get("message", "No bins require collection."))
        st.stop()

    baseline = route_info.get("baseline_distance_km", 0.0)
    total = route_info.get("total_distance_km", 0.0)
    saved = route_info.get("distance_saved_km", baseline - total)
    percent = route_info.get("improvement_percent", 0.0)

    cols = st.columns(3)
    cols[0].metric("Nearest Neighbour (round trip)", f"{baseline:.3f} km")
    cols[1].metric("After 2-opt (round trip)", f"{total:.3f} km")
    cols[2].metric("Distance saved", f"{saved:.3f} km", delta=f"{percent:.2f}%")

    if route_info.get("optimization_improved"):
        st.success(
            f"2-opt shortened the route by {saved:.3f} km ({percent:.2f}%), "
            "keeping every priority group in its order."
        )
    else:
        st.info("2-opt found no improvement. The Nearest Neighbour route is kept.")

    st.caption(
        f"Accepted 2-opt improvement rounds: {route_info.get('optimization_iterations', 0)}. "
        "This is the number of accepted changes, not the number of routes tested."
    )

    st.subheader("Route order")
    initial = route_info.get("initial_route_bin_ids", [])
    final = [s["bin_id"] for s in stops]
    st.markdown("**Nearest Neighbour**")
    st.code(" → ".join(["Depot"] + initial + ["Depot"]), language=None)
    st.markdown("**After 2-opt**")
    st.code(" → ".join(["Depot"] + final + ["Depot"]), language=None)

    st.subheader("Stop details")
    st.dataframe(
        pd.DataFrame([
            {
                "Stop": i,
                "Bin": s["bin_id"],
                "Priority": s["priority"],
                "Action": s["action"],
                "Leg (km)": f"{s['distance_from_previous_km']:.3f}",
            }
            for i, s in enumerate(stops, start=1)
        ]),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        f"Return leg to the depot: {route_info.get('return_distance_km', 0.0):.3f} km."
    )

    st.markdown("---")
    st.subheader("Map")
    render_route_map(stops, depot_point)
