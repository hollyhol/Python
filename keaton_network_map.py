from pathlib import Path

import folium
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
WORKBOOK = BASE_DIR.parent / "Data" / "Case Study Data North America.xlsx"
OUTPUT_HTML = BASE_DIR / "keaton_network_map.html"
CARTO_API_KEY = "cb1_55tt_1_3bbcc22e68fc38e0be52f2a9"


def build_map():
    branch = pd.read_excel(WORKBOOK, sheet_name="Branch")
    branch = branch[["Branch", "Lat", "Long"]].copy()
    branch.columns = ["Facility", "Lat", "Long"]

    shipments = pd.read_excel(WORKBOOK, sheet_name="NorAmerData")
    shipments["Distribution Center"] = shipments["Distribution Center"].astype(str).str.strip()
    shipments["Forward Stocking Location"] = shipments["Forward Stocking Location"].astype(str).str.strip()

    dc_codes = set(shipments["Distribution Center"].dropna().unique())
    fsl_codes = set(shipments["Forward Stocking Location"].dropna().unique())
    all_facilities = sorted(set(dc_codes) | set(fsl_codes))
    dual_purpose = sorted(set(dc_codes) & set(fsl_codes))

    facility_coords = {
        row.Facility: (float(row.Lat), float(row.Long))
        for row in branch.itertuples(index=False)
        if pd.notna(row.Lat) and pd.notna(row.Long)
    }

    node_rows = []
    for facility in all_facilities:
        if facility not in facility_coords:
            continue
        lat, lon = facility_coords[facility]
        role = "Dual-purpose DC/FSL" if facility in dual_purpose else ("DC" if facility in dc_codes else "FSL")
        node_rows.append({
            "Facility": facility,
            "Lat": lat,
            "Long": lon,
            "Role": role,
            "Shipment_Count": int((shipments["Distribution Center"] == facility).sum() + (shipments["Forward Stocking Location"] == facility).sum())
        })

    nodes = pd.DataFrame(node_rows)

    center_lat = branch["Lat"].mean()
    center_lon = branch["Long"].mean()
    network_map = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=4,
        tiles="OpenStreetMap"
    )

    lane_summary = (
        shipments.groupby(["Distribution Center", "Forward Stocking Location"], as_index=False)
        .agg(Lane_Shipments=("Shipment ID", "nunique"), Total_Weight=("SHIPMENT_CHARGEABLE_WEIGHT_LBS", "sum"))
        .sort_values("Lane_Shipments", ascending=False)
    )

    for row in lane_summary.head(80).itertuples(index=False):
        origin = facility_coords.get(row[0])
        dest = facility_coords.get(row[1])
        if origin is None or dest is None:
            continue

        line_weight = max(1.0, min(8.0, row.Lane_Shipments / 20))
        folium.PolyLine(
            [origin, dest],
            color="#7a7a7a",
            weight=line_weight,
            opacity=0.5,
            tooltip=f"{row[0]} → {row[1]} | Shipments: {row.Lane_Shipments} | Weight: {row.Total_Weight:,.0f} lbs"
        ).add_to(network_map)

    color_map = {
        "Dual-purpose DC/FSL": "purple",
        "DC": "blue",
        "FSL": "orange",
    }

    for row in nodes.itertuples(index=False):
        folium.CircleMarker(
            location=[row.Lat, row.Long],
            radius=7 if row.Role == "Dual-purpose DC/FSL" else 6,
            color=color_map[row.Role],
            fill=True,
            fill_color=color_map[row.Role],
            fill_opacity=0.85,
            popup=f"<b>{row.Facility}</b><br>Role: {row.Role}<br>Shipments: {row.Shipment_Count}",
            tooltip=f"{row.Facility} ({row.Role})",
        ).add_to(network_map)

    folium.LayerControl().add_to(network_map)
    network_map.save(str(OUTPUT_HTML))

    print(f"Saved map to: {OUTPUT_HTML}")
    print(f"Facilities plotted: {len(nodes)}")
    print(f"Dual-purpose facilities: {len(dual_purpose)}")
    print(f"Top lane count: {lane_summary['Lane_Shipments'].max()}")


if __name__ == "__main__":
    # install folium if needed
    try:
        import folium  # noqa: F401
    except ModuleNotFoundError:
        import subprocess
        subprocess.check_call(["python", "-m", "pip", "install", "folium"], shell=True)
    build_map()
