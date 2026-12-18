import math
import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="SolarAI — Hackathon MVP", layout="wide")
st.title("SolarAI: Site Sizing, NASA 2025 Forecast & Quote")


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

    temp_derate = np.clip(1.0 - 0.004 * np.maximum(df["temp"] - 25.0, 0.0), 0.82, 1.0)
    daily_kwh = capacity_kw * df["ghi"] * base_pr * shading_factor * temp_derate
    monthly = daily_kwh.resample("ME").sum()

    rows = []
    total_cashback = 0.0
    for dt, gen_kwh in monthly.items():
        gen_val = float(gen_kwh)
        self_kwh = min(gen_val * self_consume_ratio, monthly_bill_kwh)
        export_kwh = max(gen_val - self_kwh, 0.0)
        savings = (self_kwh * tariff_import_pkr) + (export_kwh * tariff_export_pkr)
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


if "project" not in st.session_state:
    st.session_state.project = {
        "lat": 33.7715,
        "lon": 72.7511,
        "roof_area_sqft": 1200.0,
        "monthly_kwh": 950.0,
        "tariff_import_pkr": 58.0,
        "tariff_export_pkr": 20.0,
        "self_consume_ratio": 0.60,
        "shading_factor": 1.0,
        "system_type": "Hybrid",
        "max_physical_kw": 0.0,
        "min_viable_kw": 0.0,
        "recommended_kw": 0.0,
        "polished_kw": 0.0,
        "annual_cashback_pkr": 0.0,
    }

p = st.session_state.project

tabs = st.tabs([
    "1. Location & Bill PDF",
    "2. Roof Shading (Optional)",
    "3. NASA 2025 & Cashback",
    "4. Excel Quote",
])

with tabs[0]:
    st.subheader("Site Location & Electricity Bill")
    col1, col2 = st.columns(2)
    with col1:
        p["lat"] = st.number_input("Latitude", value=p["lat"], format="%.4f")
        p["lon"] = st.number_input("Longitude", value=p["lon"], format="%.4f")
        p["roof_area_sqft"] = st.number_input(
            "Usable Roof Area (sq. ft.)", min_value=100.0, value=p["roof_area_sqft"], step=50.0
        )
        panel_watt = st.selectbox("Panel Wattage (W)", [585, 615, 720], index=0)
        packing_factor = st.slider("Usable Packing Factor", 0.50, 0.85, 0.70, 0.05)

    with col2:
        uploaded_bill = st.file_uploader("Upload Electricity Bill (PDF)", type=["pdf"])
        if uploaded_bill is not None:
            st.info("PDF uploaded. Connect pdfplumber/LLM parser here to auto-fill kWh & tariff.")
        p["monthly_kwh"] = st.number_input(
            "Monthly Consumption (kWh)", min_value=100.0, value=p["monthly_kwh"], step=50.0
        )
        p["tariff_import_pkr"] = st.number_input(
            "Import Tariff (PKR / kWh)", min_value=10.0, value=p["tariff_import_pkr"], step=1.0
        )
        target_offset = st.slider("Target Bill Offset (%)", 50, 120, 100, 5) / 100.0

    sqft_per_kw = (1000.0 / panel_watt) * 28.0 / packing_factor
    p["max_physical_kw"] = round(p["roof_area_sqft"] / sqft_per_kw, 2)
    p["min_viable_kw"] = round((p["monthly_kwh"] * target_offset) / 125.0, 2)
    p["recommended_kw"] = round(min(p["max_physical_kw"], p["min_viable_kw"]), 2)

    m1, m2, m3 = st.columns(3)
    m1.metric("Max Physical Capacity", f"{p['max_physical_kw']} kW")
    m2.metric("Min Viable (from Bill)", f"{p['min_viable_kw']} kW")
    m3.metric("Recommended Size", f"{p['recommended_kw']} kW")

with tabs[1]:
    st.subheader("Roof / Site Shading Analysis (Optional)")
    photos = st.file_uploader(
        "Upload roof/site photos (JPG/PNG)", type=["jpg", "jpeg", "png"], accept_multiple_files=True
    )
    if photos:
        st.image(photos, width=220)
        st.info("Connect Vision LLM here to detect parapets, tanks & shade.")
    else:
        st.caption("No photos uploaded — using satellite/default shading factor.")

    p["shading_factor"] = st.slider(
        "Shading / Obstruction Factor (1.0 = unshaded)", 0.65, 1.00, p["shading_factor"], 0.01
    )
    p["polished_kw"] = round(p["recommended_kw"] * p["shading_factor"], 2)
    st.metric(
        "Effective Capacity",
        f"{p['polished_kw']} kW",
        delta=f"{round(p['polished_kw'] - p['recommended_kw'], 2)} kW",
    )

with tabs[2]:
    st.subheader("2025 Generation & Cashback (NASA POWER)")
    cap_kw = p["polished_kw"] if p["polished_kw"] > 0 else p["recommended_kw"]

    c1, c2 = st.columns(2)
    with c1:
        p["tariff_export_pkr"] = st.number_input(
            "Export / Buyback Rate (PKR / kWh)", min_value=0.0, value=p["tariff_export_pkr"], step=1.0
        )
    with c2:
        p["self_consume_ratio"] = st.slider(
            "Direct Self-Consumption (%)", 20, 100, int(p["self_consume_ratio"] * 100), 5
        ) / 100.0

    res = calc_2025_generation_and_cashback(
        capacity_kw=cap_kw,
        lat=p["lat"],
        lon=p["lon"],
        monthly_bill_kwh=p["monthly_kwh"],
        tariff_import_pkr=p["tariff_import_pkr"],
        tariff_export_pkr=p["tariff_export_pkr"],
        self_consume_ratio=p["self_consume_ratio"],
        shading_factor=p["shading_factor"],
    )
    p["annual_cashback_pkr"] = res["annual_cashback_pkr"]

    st.caption(f"Data source: **{res['source']}** | Lat: {p['lat']}, Lon: {p['lon']}")
    k1, k2 = st.columns(2)
    k1.metric("2025 Expected Generation", f"{res['annual_kwh']:,.0f} kWh")
    k2.metric("Annual Bill Savings / Cashback", f"PKR {res['annual_cashback_pkr']:,.0f}")

    st.bar_chart(res["monthly_df"].set_index("Month")[["Self (kWh)", "Export (kWh)"]])
    st.dataframe(res["monthly_df"], use_container_width=True)

with tabs[3]:
    st.subheader("BOM & Quote Estimator (Excel Rate Sheet)")
    p["system_type"] = st.selectbox("System Type", ["On-Grid", "Hybrid", "Off-Grid"])
    excel_file = st.file_uploader("Upload Market Rates Excel (.xlsx)", type=["xlsx"])

    if excel_file is not None:
        rates_df = pd.read_excel(excel_file)
    else:
        rates_df = pd.DataFrame([
            {"item": "Solar Panels (per W)", "unit": "W", "unit_price_pkr": 36},
            {"item": "Inverter (base per kW)", "unit": "kW", "unit_price_pkr": 42000 if p["system_type"] != "On-Grid" else 28000},
            {"item": "Mounting Structure (per kW)", "unit": "kW", "unit_price_pkr": 18000},
            {"item": "DC/AC Cabling & Protection (per kW)", "unit": "kW", "unit_price_pkr": 14000},
            {"item": "Installation & Commissioning (per kW)", "unit": "kW", "unit_price_pkr": 10000},
        ])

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
