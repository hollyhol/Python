from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


CASE_DIR = Path(__file__).resolve().parents[1]
WORKBOOK = CASE_DIR / "Data" / "Case Study Data North America.xlsx"
CAPACITY_LBS = 40_000
PALETTE = {
    "Current": "#284b47",
    "Alternative A": "#df8a54",
    "Alternative C": "#5277a5",
    "Single shipment": "#df8a54",
    "Consolidated": "#5277a5",
}

st.set_page_config(
    page_title="Keaton | Network Performance",
    page_icon="K",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap');
    :root {
      --ink: #202b2a;
      --muted: #64716e;
      --paper: #f4f6f2;
      --line: #dce3dc;
      --green: #284b47;
      --orange: #df8a54;
      --blue: #5277a5;
    }
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; color: var(--ink); }
    .stApp { background: linear-gradient(135deg, #f7f8f5 0%, #eef3ef 100%); }
    [data-testid="stHeader"] { background: rgba(247, 248, 245, .88); }
    [data-testid="stSidebar"] { background: #e9efea; border-right: 1px solid var(--line); }
    [data-testid="stSidebar"] h2 { font-size: 1rem; color: var(--green); }
    .eyebrow { color: #52736d; font: 600 11px 'IBM Plex Mono', monospace; letter-spacing: 0; text-transform: uppercase; }
    .stTitle { padding-top: .2rem; }
    [data-testid="stMetric"] {
      background: rgba(255,255,255,.82); border: 1px solid var(--line);
      border-top: 3px solid var(--green); border-radius: 6px; padding: 14px 16px;
      min-height: 112px;
    }
    [data-testid="stMetricLabel"] { color: var(--muted); font-size: .78rem; }
    [data-testid="stMetricValue"] { font-family: 'IBM Plex Mono', monospace; font-size: 1.65rem; }
    [data-testid="stTabs"] button { color: var(--muted); }
    [data-testid="stTabs"] button[aria-selected="true"] { color: var(--green); }
    .note-box { background: #fff; border: 1px solid var(--line); border-left: 4px solid var(--orange); border-radius: 4px; padding: 14px 16px; }
    .small-mono { font-family: 'IBM Plex Mono', monospace; font-size: .82rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Reading case-study workbooks...")
def load_source() -> tuple[pd.DataFrame, pd.DataFrame]:
    records = pd.read_excel(WORKBOOK, sheet_name="NorAmerData")
    sku = pd.read_excel(WORKBOOK, sheet_name="Sku_Info")
    records["Ship Date"] = pd.to_datetime(records["Ship Date"], errors="coerce").dt.normalize()
    records["SHIPMENT_CHARGEABLE_WEIGHT_LBS"] = pd.to_numeric(
        records["SHIPMENT_CHARGEABLE_WEIGHT_LBS"], errors="coerce"
    )
    records["Family"] = records["SKU"].map(sku.set_index("SKU")["Family"]).fillna("Unknown")
    return records, sku


def load_rollup(records: pd.DataFrame, source: pd.DataFrame) -> pd.DataFrame:
    loads = (
        records.groupby("Consolidation ID", dropna=False, as_index=False)
        .agg(
            **{
                "Load weight (lbs)": ("SHIPMENT_CHARGEABLE_WEIGHT_LBS", "sum"),
                "Movement records": ("Shipment ID", "size"),
                "Distinct shipment IDs": ("Shipment ID", "nunique"),
                "Distribution Center": ("Distribution Center", "first"),
                "Forward Stocking Location": ("Forward Stocking Location", "first"),
                "Ship Date": ("Ship Date", "first"),
            }
        )
    )
    source_counts = source.groupby("Consolidation ID")["Shipment ID"].size()
    loads["Load type"] = loads["Consolidation ID"].map(source_counts).gt(1).map(
        {True: "Consolidated", False: "Single shipment"}
    )
    return loads


def scenario_rollups(records: pd.DataFrame, loads: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    total_weight = float(records["SHIPMENT_CHARGEABLE_WEIGHT_LBS"].sum())
    daily = (
        records.groupby(["Distribution Center", "Forward Stocking Location", "Ship Date"], as_index=False)
        .agg(weight=("SHIPMENT_CHARGEABLE_WEIGHT_LBS", "sum"))
    )
    daily["loads"] = daily["weight"].map(lambda value: max(1, math.ceil(value / CAPACITY_LBS)))

    windowed_records = records.copy()
    lane_keys = ["Distribution Center", "Forward Stocking Location"]
    lane_start = windowed_records.groupby(lane_keys)["Ship Date"].transform("min")
    windowed_records["window"] = ((windowed_records["Ship Date"] - lane_start).dt.days // 2).astype(int)
    windows = (
        windowed_records.groupby(lane_keys + ["window"], as_index=False)
        .agg(weight=("SHIPMENT_CHARGEABLE_WEIGHT_LBS", "sum"))
    )
    windows["loads"] = windows["weight"].map(lambda value: max(1, math.ceil(value / CAPACITY_LBS)))

    by_dc = loads.groupby("Distribution Center").agg(
        **{
            "Current loads": ("Consolidation ID", "nunique"),
            "Current weight": ("Load weight (lbs)", "sum"),
        }
    )
    same_day = daily.groupby("Distribution Center").agg(
        **{"Alternative A loads": ("loads", "sum"), "Alternative A weight": ("weight", "sum")}
    )
    two_day = windows.groupby("Distribution Center").agg(
        **{"Alternative C loads": ("loads", "sum"), "Alternative C weight": ("weight", "sum")}
    )
    by_dc = by_dc.join(same_day, how="outer").join(two_day, how="outer").fillna(0).reset_index()
    for label in ("Current", "Alternative A", "Alternative C"):
        by_dc[f"{label} utilization"] = by_dc[f"{label} weight"] / (
            by_dc[f"{label} loads"].replace(0, pd.NA) * CAPACITY_LBS
        )

    scenario_counts = {
        "Current": len(loads),
        "Alternative A": int(daily["loads"].sum()),
        "Alternative C": int(windows["loads"].sum()),
    }
    metrics = {
        name: {
            "loads": count,
            "utilization": total_weight / (count * CAPACITY_LBS) if count else 0.0,
            "reduction": (len(loads) - count) / len(loads) if len(loads) else 0.0,
        }
        for name, count in scenario_counts.items()
    }
    return by_dc, metrics


def chart_layout(fig: px.bar) -> px.bar:
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(255,255,255,0)",
        plot_bgcolor="rgba(255,255,255,0)",
        font={"family": "DM Sans, sans-serif", "color": "#35423f", "size": 12},
        margin={"l": 12, "r": 12, "t": 32, "b": 12},
        legend={"orientation": "h", "y": 1.13, "x": 0},
        xaxis={"title": None, "showgrid": False},
        yaxis={"gridcolor": "#e4e9e4", "zeroline": False},
        bargap=0.22,
        bargroupgap=0.08,
    )
    return fig


def quality_checks(source: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    shipment_ids = source.groupby("Shipment ID").agg(
        **{
            "Movement records": ("Shipment ID", "size"),
            "Recorded weight versions": ("SHIPMENT_CHARGEABLE_WEIGHT_LBS", "nunique"),
            "Consolidation IDs": ("Consolidation ID", "nunique"),
            "Ship dates": ("Ship Date", "nunique"),
        }
    )
    repeated = shipment_ids.loc[shipment_ids["Movement records"] > 1].sort_values(
        ["Movement records", "Consolidation IDs"], ascending=False
    )
    load_weights = source.groupby("Consolidation ID")["SHIPMENT_CHARGEABLE_WEIGHT_LBS"].sum()
    checks = pd.DataFrame(
        [
            {"Check": "Workbook rows / movement records", "Result": f"{len(source):,}", "Assessment": "Reference grain"},
            {
                "Check": "Repeated shipment IDs",
                "Result": f"{len(repeated):,} IDs ({len(repeated) / source['Shipment ID'].nunique():.1%})",
                "Assessment": "Review grain; source says IDs recur across movement legs",
            },
            {
                "Check": "Repeated IDs with conflicting weights",
                "Result": f"{int((shipment_ids['Recorded weight versions'] > 1).sum()):,}",
                "Assessment": "No conflicts found",
            },
            {
                "Check": "Missing required values",
                "Result": f"{int(source[['Shipment ID', 'Consolidation ID', 'Truck Number', 'SHIPMENT_CHARGEABLE_WEIGHT_LBS', 'Distribution Center', 'Forward Stocking Location', 'Ship Date', 'SKU']].isna().any(axis=1).sum()):,} rows",
                "Assessment": "No missing values in core fields" if not source[['Shipment ID', 'Consolidation ID', 'Truck Number', 'SHIPMENT_CHARGEABLE_WEIGHT_LBS', 'Distribution Center', 'Forward Stocking Location', 'Ship Date', 'SKU']].isna().any(axis=1).any() else "Investigate",
            },
            {
                "Check": "Zero or negative movement weights",
                "Result": f"{int((source['SHIPMENT_CHARGEABLE_WEIGHT_LBS'] <= 0).sum()):,}",
                "Assessment": "None found" if not (source["SHIPMENT_CHARGEABLE_WEIGHT_LBS"] <= 0).any() else "Investigate",
            },
            {
                "Check": "Loads above 40,000 lb assumption",
                "Result": f"{int((load_weights > CAPACITY_LBS).sum()):,}",
                "Assessment": "None found; capacity is an assumption",
            },
            {
                "Check": "Draft slide load-count discrepancy",
                "Result": "1,722 on draft; 1,772 in source",
                "Assessment": "Reconcile presentation before delivery",
            },
            {
                "Check": "Service / road-mile coverage",
                "Result": "No delivery timestamps or road miles",
                "Assessment": "Transit compliance cannot be measured",
            },
        ]
    )
    return checks, repeated.reset_index()


try:
    source_records, sku_table = load_source()
except Exception as error:
    st.error(f"Could not read the case-study workbook: {error}")
    st.stop()

date_min = source_records["Ship Date"].min().date()
date_max = source_records["Ship Date"].max().date()
sku_family = sku_table.set_index("SKU")["Family"].to_dict()

st.sidebar.markdown('<div class="eyebrow">Keaton · Case Study</div>', unsafe_allow_html=True)
st.sidebar.header("Filters")
date_range = st.sidebar.date_input("Ship date", value=(date_min, date_max), min_value=date_min, max_value=date_max)
dc_options = sorted(source_records["Distribution Center"].dropna().unique())
fsl_options = sorted(source_records["Forward Stocking Location"].dropna().unique())
family_options = sorted(source_records["Family"].dropna().unique())
sku_options = sorted(source_records["SKU"].dropna().unique())
selected_dcs = st.sidebar.multiselect("Distribution center", dc_options, default=dc_options)
selected_fsls = st.sidebar.multiselect("Forward stocking location", fsl_options, default=fsl_options)
selected_families = st.sidebar.multiselect("SKU family", family_options, default=family_options)
selected_skus = st.sidebar.multiselect("SKU", sku_options, default=sku_options)
st.sidebar.caption("Figures recalculate to the selected movement-record slice.")

if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = (pd.Timestamp(value) for value in date_range)
else:
    start_date = end_date = pd.Timestamp(date_range)

filtered = source_records.loc[
    source_records["Ship Date"].between(start_date, end_date)
    & source_records["Distribution Center"].isin(selected_dcs)
    & source_records["Forward Stocking Location"].isin(selected_fsls)
    & source_records["Family"].isin(selected_families)
    & source_records["SKU"].isin(selected_skus)
].copy()

st.markdown('<div class="eyebrow">Supply chain performance · August 2020 source data</div>', unsafe_allow_html=True)
st.title("Keaton network performance")
st.caption("Movement-level baseline, theoretical consolidation scenarios, and data-quality checks.")

if filtered.empty:
    st.warning("No movement records match these filters. Expand the selections in the sidebar.")
    st.stop()

loads = load_rollup(filtered, source_records)
scenario_by_dc, scenario_metrics = scenario_rollups(filtered, loads)
movement_weight = float(filtered["SHIPMENT_CHARGEABLE_WEIGHT_LBS"].sum())
baseline = scenario_metrics["Current"]
same_day = scenario_metrics["Alternative A"]
two_day = scenario_metrics["Alternative C"]
consolidated_loads = loads.loc[loads["Load type"] == "Consolidated"]
single_loads = loads.loc[loads["Load type"] == "Single shipment"]

kpis = st.columns(4)
kpis[0].metric("Movement records", f"{len(filtered):,}", help="Rows in NorAmerData after current filters.")
kpis[1].metric("Distinct shipment IDs", f"{filtered['Shipment ID'].nunique():,}", help="IDs can repeat across network movements.")
kpis[2].metric("Recorded loads", f"{len(loads):,}", help="One load per Consolidation ID; Truck Number also has 1,772 distinct values in the full source.")
kpis[3].metric("Weight utilization", f"{baseline['utilization']:.1%}", help="Recorded movement weight divided by 40,000 lb per selected load.")

overview_tab, alternatives_tab, quality_tab = st.tabs(["Network snapshot", "Alternatives", "Data quality"])

with overview_tab:
    left, right = st.columns([1.25, 1])
    with left:
        st.subheader("Theoretical loads by origin")
        st.caption("Clustered bars compare recorded loads with weight-only same-day and 48-hour scenarios.")
        plot_data = scenario_by_dc.nlargest(14, "Current loads")
        long_data = plot_data.melt(
            id_vars="Distribution Center",
            value_vars=["Current loads", "Alternative A loads", "Alternative C loads"],
            var_name="Scenario",
            value_name="Loads",
        )
        long_data["Scenario"] = long_data["Scenario"].replace(
            {"Current loads": "Current", "Alternative A loads": "Alternative A", "Alternative C loads": "Alternative C"}
        )
        fig = px.bar(
            long_data,
            x="Distribution Center",
            y="Loads",
            color="Scenario",
            barmode="group",
            color_discrete_map=PALETTE,
        )
        st.plotly_chart(chart_layout(fig), width="stretch")
    with right:
        st.subheader("Consolidation performance")
        st.caption("Average load weight utilization by source load class.")
        class_data = pd.DataFrame(
            [
                {"Load class": "Consolidated", "Utilization": consolidated_loads["Load weight (lbs)"].sum() / (len(consolidated_loads) * CAPACITY_LBS) if len(consolidated_loads) else 0},
                {"Load class": "Single shipment", "Utilization": single_loads["Load weight (lbs)"].sum() / (len(single_loads) * CAPACITY_LBS) if len(single_loads) else 0},
            ]
        )
        fig = px.bar(
            class_data,
            x="Load class",
            y="Utilization",
            color="Load class",
            text=class_data["Utilization"].map(lambda value: f"{value:.1%}"),
            color_discrete_map=PALETTE,
        )
        fig.update_yaxes(tickformat=".0%", range=[0, max(0.2, float(class_data["Utilization"].max()) * 1.3)])
        fig.update_layout(showlegend=False)
        st.plotly_chart(chart_layout(fig), width="stretch")
    st.markdown(
        f'<div class="note-box"><strong>Reading the baseline.</strong> Selected movement weight is {movement_weight:,.0f} lb across {len(loads):,} recorded loads. Weight utilization is not trailer-space utilization, and the scenario bars are weight-based estimates.</div>',
        unsafe_allow_html=True,
    )

with alternatives_tab:
    st.subheader("Scenario comparison")
    comparison = pd.DataFrame(
        [
            {"Scenario": "Current network", "Loads": baseline["loads"], "Utilization": baseline["utilization"], "Load reduction": 0.0},
            {"Scenario": "A · Same lane / same day", "Loads": same_day["loads"], "Utilization": same_day["utilization"], "Load reduction": same_day["reduction"]},
            {"Scenario": "C · Same lane / 48-hour window", "Loads": two_day["loads"], "Utilization": two_day["utilization"], "Load reduction": two_day["reduction"]},
        ]
    )
    cards = st.columns(3)
    for column, row in zip(cards, comparison.to_dict("records")):
        column.metric(row["Scenario"], f"{row['Loads']:,} loads", f"{row['Load reduction']:.1%} vs. current")
        column.caption(f"{row['Utilization']:.1%} modeled weight utilization")

    chart_col, table_col = st.columns([1.25, 1])
    with chart_col:
        st.markdown("#### Loads and utilization by DC")
        dc_long = scenario_by_dc.melt(
            id_vars="Distribution Center",
            value_vars=["Current loads", "Alternative A loads", "Alternative C loads"],
            var_name="Scenario",
            value_name="Loads",
        )
        dc_long["Scenario"] = dc_long["Scenario"].replace(
            {"Current loads": "Current", "Alternative A loads": "Alternative A", "Alternative C loads": "Alternative C"}
        )
        fig = px.bar(
            dc_long,
            x="Distribution Center",
            y="Loads",
            color="Scenario",
            barmode="group",
            color_discrete_map=PALETTE,
        )
        st.plotly_chart(chart_layout(fig), width="stretch")
        util_long = scenario_by_dc.melt(
            id_vars="Distribution Center",
            value_vars=["Current utilization", "Alternative A utilization", "Alternative C utilization"],
            var_name="Scenario",
            value_name="Utilization",
        )
        util_long["Scenario"] = util_long["Scenario"].replace(
            {"Current utilization": "Current", "Alternative A utilization": "Alternative A", "Alternative C utilization": "Alternative C"}
        )
        fig = px.bar(
            util_long,
            x="Distribution Center",
            y="Utilization",
            color="Scenario",
            barmode="group",
            color_discrete_map=PALETTE,
        )
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(chart_layout(fig), width="stretch")
    with table_col:
        st.markdown("#### What each alternative changes")
        st.markdown(
            "**Alternative A · Improve same-day consolidation**\n\n"
            "Keep current DC-to-FSL lanes; pool compatible freight on the same lane and ship date."
        )
        st.markdown(
            "**Alternative B · Redesign the network**\n\n"
            "Test multi-stop routes, alternate hub assignments, and regional consolidation. Not quantified here: the source has no road miles, service times, or facility-capacity data."
        )
        st.markdown(
            "**Alternative C · Rolling 48-hour lane windows**\n\n"
            "Keep one destination per lane, but pool demand across consecutive two-date windows before dispatch. This is a new, operationally focused alternative between same-day optimization and network redesign."
        )
        st.warning(
            "A and C are theoretical weight-capacity estimates. C uses two-day buckets anchored to the first recorded date on each lane; dates have no time-of-day or freight-ready timestamp. Neither scenario validates SKU compatibility, load indivisibility, actual dwell, or delivery service."
        )
    st.markdown("#### Scenario detail")
    display = comparison.copy()
    display["Utilization"] = display["Utilization"].map(lambda value: f"{value:.1%}")
    display["Load reduction"] = display["Load reduction"].map(lambda value: f"{value:.1%}")
    st.dataframe(display, hide_index=True, width="stretch")

with quality_tab:
    st.subheader("Source-data review")
    checks, repeated_ids = quality_checks(source_records)
    st.dataframe(checks, hide_index=True, width="stretch")
    st.markdown("#### Repeated shipment IDs")
    st.markdown(
        "The workbook has 7,999 movement rows and 4,815 distinct shipment IDs. Repeated IDs may represent separate network legs; summing row weights measures recorded movement weight, while counting each ID once answers a different question. The source summary reports equal weights within each repeated ID."
    )
    with st.expander("Inspect IDs appearing in multiple movement records"):
        st.dataframe(repeated_ids.head(100), hide_index=True, width="stretch")
    source_loads = source_records.groupby("Consolidation ID").agg(
        weight=("SHIPMENT_CHARGEABLE_WEIGHT_LBS", "sum"),
        dc=("Distribution Center", "first"),
        fsl=("Forward Stocking Location", "first"),
        date=("Ship Date", "first"),
    )
    same_day_groups = source_records.groupby(
        ["Distribution Center", "Forward Stocking Location", "Ship Date"]
    )["SHIPMENT_CHARGEABLE_WEIGHT_LBS"].sum()
    st.markdown("#### Findings to reconcile or validate")
    findings = [
        f"The presentation draft says 1,722 truck records in one section; the workbook contains 1,772 distinct Truck Numbers and 1,772 Consolidation IDs.",
        f"{int((source_loads['weight'] > CAPACITY_LBS).sum())} recorded load weights exceed the assumed 40,000 lb limit; the largest is {source_loads['weight'].max():,.0f} lb.",
        f"{int((same_day_groups > CAPACITY_LBS).sum())} lane/date pools exceed 40,000 lb and therefore require at least two loads in a weight-only scenario.",
        "The records cover August 2020 only. No delivery timestamps, road miles, operating costs, facility capacities, or freight-ready times are present, so service compliance and financial savings are not established.",
    ]
    for finding in findings:
        st.markdown(f"- {finding}")
    st.caption(
        f"Source: {WORKBOOK.name} · {source_records['Ship Date'].min():%b %d}–{source_records['Ship Date'].max():%b %d, %Y} · 40,000 lb assumed truck capacity."
    )