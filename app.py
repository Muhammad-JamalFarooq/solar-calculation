import math
import io
import numpy as np
import pandas as pd
import requests
import streamlit as st
from PIL import Image

try:
    from streamlit_drawable_canvas import st_canvas
    HAS_CANVAS = True
except Exception:
    HAS_CANVAS = False

st.set_page_config(page_title="SolarAI — Updated Hackathon MVP", layout="wide")
st.title("SolarAI: System Selection, Satellite Area, NASA 2025 & Quote")


# ------------------------------------------------------------------
# Geo / Satellite Helpers (No API key required)
# ------------------------------------------------------------------
def latlon_to_tile(lat: float, lon: float, zoom: int):
    lat_rad = math.radians(lat)
    n = 2.0 ** zoom
    x_tile = (lon + 180.0) / 360.0 * n
    y_tile = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n
    return x_tile, y_tile


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_satellite_patch(lat: float, lon: float, zoom: int = 19, grid_n: int = 3):
    """Fetch an N x N Esri World Imagery satellite patch centered near (lat, lon)."""
    tile_size = 256
    cx, cy = latlon_to_tile(lat, lon, zoom)
    base_x = math.floor(cx) - grid_n // 2
    base_y = math.floor(cy) - grid_n // 2

    canvas = Image.new("RGB", (grid_n * tile_size, grid_n * tile_size), (30, 30, 30))
    headers = {"User-Agent": "SolarAI-Hackathon/1.0"}
    ok_tiles = 0

    for dx in range(grid_n):
        for dy in range(grid_n):
            tx, ty = base_x + dx, base_y + dy
            url = (
                f"https://server.arcgisonline.com/ArcGIS/rest/services/"
                f"World_Imagery/MapServer/tile/{zoom}/{ty}/{tx}"
            )
            try:
                r = requests.get(url, headers=headers, timeout=12)
                if r.status_code == 200:
                    tile = Image.open(io.BytesIO(r.content)).convert("RGB")
                    canvas.paste(tile, (dx * tile_size, dy * tile_size))
                    ok_tiles += 1
            except Exception:
                pass

    meters_per_px = 156543.03392 * math.cos(math.radians(lat)) / (2 ** zoom)
    return canvas, meters_per_px, ok_tiles


def shoelace_area_sqft(points_xy: list[tuple[float, float]], meters_per_px: float) -> float:
    if len(points_xy) < 3:
        return 0.0
    area_px2 = 0.0
    n = len(points_xy)
    for i in range(n):
        x1, y1 = points_xy[i]
        x2, y2 = points_xy[(i + 1) % n]
        area_px2 += (x1 * y2) - (x2 * y1)
    area_m2 = abs(area_px2) * 0.5 * (meters_per_px ** 2)
    return area_m2 * 10.7639


def extract_polygon_points_from_canvas(json_data: dict | None) -> list[tuple[float, float]]:
    if not json_data or "objects" not in json_data:
        return []
    pts = []
    for obj in json_data["objects"]:
        obj_type = obj.get("type")
        if obj_type == "polygon" and "points" in obj:
            pts = [(float(p["x"]), float(p["y"])) for p in obj["points"]]
        elif obj_type == "path" and "path" in obj:
            for cmd in obj["path"]:
                if len(cmd) >= 3 and cmd[0] in ("M", "L", "Q"):
                    pts.append((float(cmd[-2]), float(cmd[-1])))
        elif obj_type == "rect":
            left = float(obj.get("left", 0))
            top = float(obj.get("top", 0))
            w = float(obj.get("width", 0)) * float(obj.get("scaleX", 1))
            h = float(obj.get("height", 0)) * float(obj.get("scaleY", 1))
            pts = [(left, top), (left + w, top), (left + w, top + h), (left, top + h)]
    return pts


# ------------------------------------------------------------------
# NASA POWER 2025 Helpers
# ------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def fetch_nasa_2025(lat: float, lon: float) -> pd.DataFrame:
    url = "https://power.larc.nasa.gov/api/temporal/daily/point"
    params = {
        "parameters": "ALLSKY_SFC_SW_DWN,T2M",
        "community": "RE",
        "latitude": lat,
        "longitude": lon,
        "start": "20250101",
        "end": "20251231",
        "format": "JSON",
    }
    resp = requests.get(url, params=params, timeout=25)
    resp.raise_for_status()
    data = resp.json()["properties"]["parameter"]
    df = pd.DataFrame({
        "ghi": pd.Series(data["ALLSKY_SFC_SW_DWN"], dtype="float64"),
        "temp": pd.Series(data["T2M"], dtype="float64"),
    })
    df.index = pd.to_datetime(df.index, format="%Y%m%d")
    return df.replace(-999.0, np.nan).interpolate(limit_direction="both")


def calc_2025_generation_and_cashback(
    capacity_kw: float,
    lat: float,
    lon: float,
    monthly_bill_kwh: float,
    tariff_import_pkr: float,
    tariff_export_pkr: float,
    self_consume_ratio: float,
    system_type: str,
    shading_factor: float = 1.0,
    base_pr: float = 0.80,
) -> dict:
    try:
        df = fetch_nasa_2025(lat, lon)
        source = "NASA POWER (2025 Daily)"
    except Exception:
        idx = pd.date_range("2025-01-01", "2025-12-31", freq="D")
        m_ghi = np.array([3.8, 4.5, 5.4, 6.2, 6.7, 6.5, 5.8, 5.5, 5.4, 4.9, 4.1, 3.6])
        m_tmp = np.array([13, 16, 22, 28, 33, 35, 32, 31, 30, 25, 19, 14])
        df = pd.DataFrame({
            "ghi": [m_ghi[d.month - 1] for d in idx],
            "temp": [m_tmp[d.month - 1] for d in idx],
        }, index=idx)
        source = "Offline Fallback (NASA API unreachable)"

    # Isolated/Off-grid has no grid export credit
    effective_export_rate = 0.0 if system_type == "Isolated" else tariff_export_pkr
    effective_self_ratio = 1.0 if system_type == "Isolated" else self_consume_ratio

    temp_derate = np.clip(1.0 - 0.004 * np.maximum(df["temp"] - 25.0, 0.0), 0.82, 1.0)
    daily_kwh = capacity_kw * df["ghi"] * base_pr * shading_factor * temp_derate
    monthly = daily_kwh.resample("ME").sum()

    rows = []
    total_cashback = 0.0
    for dt, gen_kwh in monthly.items():
        gen_val = float(gen_kwh)
        # Need-first: pehle ghar/office ki monthly zaroorat poori, baqi export
        self_kwh = min(gen_val, monthly_bill_kwh)
        export_kwh = 0.0 if system_type == "Isolated" else max(gen_val - self_kwh, 0.0)
        savings = (self_kwh * tariff_import_pkr) + (export_kwh * effective_export_rate)
        total_cashback += savings
        rows.append({
            "Month": dt.strftime("%b"),
            "Gen (kWh)": round(gen_val, 1),
            "Self (kWh)": round(self_kwh, 1),
            "Export (kWh)": round(export_kwh, 1),
            "Savings (PKR)": round(savings, 0),
        })

    return {
        "source": source,
        "annual_kwh": round(float(monthly.sum()), 1),
        "annual_cashback_pkr": round(total_cashback, 0),
        "monthly_df": pd.DataFrame(rows),
    }


# ------------------------------------------------------------------
# Session State
# ------------------------------------------------------------------
if "project" not in st.session_state:
    st.session_state.project = {
        "system_type": "Hybrid",
        "lat": 33.7715,
        "lon": 72.7511,
        "annual_kwh": 11400.0,
        "monthly_kwh": 950.0,
        "tariff_import_pkr": 58.0,
        "tariff_export_pkr": 20.0,
        "self_consume_ratio": 0.60,
        "drawn_area_sqft": 1200.0,
        "shading_factor": 1.0,
        "max_physical_kw": 0.0,
        "min_viable_kw": 0.0,
        "recommended_kw": 0.0,
        "polished_kw": 0.0,
        "annual_cashback_pkr": 0.0,
    }

p = st.session_state.project

tabs = st.tabs([
    "1. System, Location & Bill",
    "2. Satellite Draw Area",
    "3. Shading (Optional)",
    "4. NASA 2025 & Cashback",
    "5. Excel Quote",
])

# ------------------------------------------------------------------
# TAB 1: System Type FIRST + Lat/Lon + Bill PDF / Yearly Units
# ------------------------------------------------------------------
with tabs[0]:
    st.subheader("Step 1: System Type, Location & Annual Usage")
    p["system_type"] = st.radio(
        "Which solar system are you interested in?",
        ["Hybrid", "Grid-Tied", "Isolated"],
        index=["Hybrid", "Grid-Tied", "Isolated"].index(p["system_type"]),
        horizontal=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        p["lat"] = st.number_input("Latitude", value=p["lat"], format="%.4f")
        p["lon"] = st.number_input("Longitude", value=p["lon"], format="%.4f")
        panel_watt = st.selectbox("Panel Wattage (W)", [585, 615, 720], index=0)
        packing_factor = st.slider("Usable Packing Factor", 0.50, 0.85, 0.70, 0.05)

    with col2:
        uploaded_bill = st.file_uploader("Upload Electricity Bill (PDF - Optional)", type=["pdf"])
        if uploaded_bill is not None:
            st.info("Bill PDF attached. Enter/verify its yearly units below (or hook pdfplumber/LLM parser).")
        p["annual_kwh"] = st.number_input(
            "Annual Usage (kWh / year)", min_value=500.0, value=p["annual_kwh"], step=200.0
        )
        p["monthly_kwh"] = round(p["annual_kwh"] / 12.0, 1)
        st.caption(f"Derived Monthly Average: **{p['monthly_kwh']} kWh/month**")

        p["tariff_import_pkr"] = st.number_input(
            "Import / Retail Tariff (PKR / kWh)", min_value=10.0, value=p["tariff_import_pkr"], step=1.0
        )
        target_offset = st.slider("Target Bill Offset (%)", 50, 120, 100, 5) / 100.0

# ------------------------------------------------------------------
# TAB 2: Satellite Image + Draw Polygon / Line -> Total Area
# ------------------------------------------------------------------
with tabs[1]:
    st.subheader("Step 2: Satellite View & Solar Installation Area")
    sat_img, meters_per_px, ok_tiles = fetch_satellite_patch(p["lat"], p["lon"], zoom=19, grid_n=3)
    st.caption(f"Satellite tiles loaded: {ok_tiles}/9 | Scale: ~{meters_per_px:.2f} m/px")

    calc_area_sqft = p["drawn_area_sqft"]

    if HAS_CANVAS:
        display_img = sat_img.resize((540, 540))
        scale_factor = sat_img.width / 540.0
        mode_label = st.radio("Drawing Mode", ["polygon", "rect", "freedraw"], horizontal=True)
        canvas_res = st_canvas(
            fill_color="rgba(255, 200, 0, 0.28)",
            stroke_width=3,
            stroke_color="#FFD000",
            background_image=display_img,
            update_streamlit=True,
            height=540,
            width=540,
            drawing_mode=mode_label,
            key="sat_canvas",
        )
        pts = extract_polygon_points_from_canvas(canvas_res.json_data if canvas_res else None)
        if len(pts) >= 3:
            scaled_pts = [(x * scale_factor, y * scale_factor) for x, y in pts]
            calc_area_sqft = round(shoelace_area_sqft(scaled_pts, meters_per_px), 1)
            st.success(f"Calculated Drawn Area: **{calc_area_sqft:,.1f} sq. ft.**")
        else:
            st.info("Draw a closed polygon/rectangle on the satellite image to auto-calculate area.")
    else:
        st.image(sat_img, caption="Satellite view (fallback mode: install streamlit-drawable-canvas for freehand drawing)")

    p["drawn_area_sqft"] = st.number_input(
        "Confirmed Installation Area (sq. ft.)", min_value=50.0, value=float(calc_area_sqft), step=25.0
    )

    sqft_per_kw = (1000.0 / panel_watt) * 28.0 / packing_factor
    p["max_physical_kw"] = round(p["drawn_area_sqft"] / sqft_per_kw, 2)
    p["min_viable_kw"] = round((p["monthly_kwh"] * target_offset) / 125.0, 2)
    p["recommended_kw"] = round(min(p["max_physical_kw"], p["min_viable_kw"]), 2)

    m1, m2, m3 = st.columns(3)
    m1.metric("Max Physical Capacity", f"{p['max_physical_kw']} kW")
    m2.metric("Min Viable (from Usage)", f"{p['min_viable_kw']} kW")
    m3.metric("Recommended Size", f"{p['recommended_kw']} kW")

# ------------------------------------------------------------------
# TAB 3: Optional Shading
# ------------------------------------------------------------------
with tabs[2]:
    st.subheader("Step 3: Roof Shading Adjustment (Optional)")
    photos = st.file_uploader(
        "Upload roof/site photos (JPG/PNG - Optional)", type=["jpg", "jpeg", "png"], accept_multiple_files=True
    )
    if photos:
        st.image(photos, width=220)
    p["shading_factor"] = st.slider(
        "Shading Factor (1.0 = unshaded)", 0.65, 1.00, p["shading_factor"], 0.01
    )
    p["polished_kw"] = round(p["recommended_kw"] * p["shading_factor"], 2)
    st.metric("Polished Capacity", f"{p['polished_kw']} kW")

# ------------------------------------------------------------------
# TAB 4: NASA 2025 Generation & Cashback
# ------------------------------------------------------------------
with tabs[3]:
    st.subheader("Step 4: NASA 2025 Generation & Cashback")
    cap_kw = p["polished_kw"] if p["polished_kw"] > 0 else p["recommended_kw"]

    if p["system_type"] == "Isolated":
        st.info("Isolated / Off-Grid selected: export credit is 0 PKR/kWh; savings reflect self-consumed energy.")
        p["tariff_export_pkr"] = 0.0
        p["self_consume_ratio"] = 1.0
    else:
        c1, c2 = st.columns(2)
        with c1:
            p["tariff_export_pkr"] = st.number_input(
                "Export / Buyback Rate (PKR / kWh)", min_value=0.0, value=p["tariff_export_pkr"], step=1.0
            )
        with c2:
            p["self_consume_ratio"] = st.slider(
                "Self-Consumption (%)", 20, 100, int(p["self_consume_ratio"] * 100), 5
            ) / 100.0

    res = calc_2025_generation_and_cashback(
        capacity_kw=cap_kw,
        lat=p["lat"],
        lon=p["lon"],
        monthly_bill_kwh=p["monthly_kwh"],
        tariff_import_pkr=p["tariff_import_pkr"],
        tariff_export_pkr=p["tariff_export_pkr"],
        self_consume_ratio=p["self_consume_ratio"],
        system_type=p["system_type"],
        shading_factor=p["shading_factor"],
    )
    p["annual_cashback_pkr"] = res["annual_cashback_pkr"]

    st.caption(f"Source: **{res['source']}** | System: **{p['system_type']}**")
    k1, k2 = st.columns(2)
    k1.metric("2025 Generation", f"{res['annual_kwh']:,.0f} kWh")
    k2.metric("Annual Savings / Cashback", f"PKR {res['annual_cashback_pkr']:,.0f}")
    st.bar_chart(res["monthly_df"].set_index("Month")[["Self (kWh)", "Export (kWh)"]])
    st.dataframe(res["monthly_df"], use_container_width=True)

# ------------------------------------------------------------------
# TAB 5: Excel Quote & Payback
# ------------------------------------------------------------------
with tabs[4]:
    st.subheader("Step 5: Quote Estimate (Excel Rate Sheet)")
    excel_file = st.file_uploader("Upload Market Rates Excel (.xlsx)", type=["xlsx"])

    if excel_file is not None:
        rates_df = pd.read_excel(excel_file)
    else:
        inv_rate = 28000 if p["system_type"] == "Grid-Tied" else 42000
        rows = [
            {"item": "Solar Panels (per W)", "unit": "W", "unit_price_pkr": 36},
            {"item": f"Inverter ({p['system_type']})", "unit": "kW", "unit_price_pkr": inv_rate},
            {"item": "Mounting Structure", "unit": "kW", "unit_price_pkr": 18000},
            {"item": "DC/AC Cabling & Protection", "unit": "kW", "unit_price_pkr": 14000},
            {"item": "Installation & Commissioning", "unit": "kW", "unit_price_pkr": 10000},
        ]
        if p["system_type"] in ("Hybrid", "Isolated"):
            rows.append({"item": "Battery Storage Bank (est. per kW)", "unit": "kW", "unit_price_pkr": 55000})
        rates_df = pd.DataFrame(rows)

    qty_kw = max(1, math.ceil(cap_kw))
    if {"item", "unit", "unit_price_pkr"}.issubset(rates_df.columns):
        quote_rows = []
        for _, row in rates_df.iterrows():
            qty = qty_kw * 1000 if str(row["unit"]).strip().lower() == "w" else qty_kw
            line_total = qty * float(row["unit_price_pkr"])
            quote_rows.append({
                "Item": row["item"],
                "Qty": qty,
                "Unit": row["unit"],
                "Unit Price (PKR)": row["unit_price_pkr"],
                "Line Total (PKR)": line_total,
            })
        quote_df = pd.DataFrame(quote_rows)
        st.table(quote_df)
        total_cost = float(quote_df["Line Total (PKR)"].sum())
        payback_yrs = total_cost / max(p["annual_cashback_pkr"], 1.0)
        q1, q2 = st.columns(2)
        q1.metric("Estimated Turnkey Cost", f"PKR {total_cost:,.0f}")
        q2.metric("Simple Payback", f"{payback_yrs:.1f} years")
