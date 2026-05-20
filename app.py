import io
import re
from typing import Tuple, Optional

import numpy as np
import pandas as pd
import streamlit as st


# -----------------------------
# Page config
# -----------------------------
st.set_page_config(
    page_title="UIO Demand Forecast Model",
    layout="wide"
)

st.title("UIO Demand Forecast Model")
st.caption("Forecast demand using UIO by vehicle age, probabilistic VMT, mileage-band incidence rates, and mileage-band units per repair.")


# -----------------------------
# Helpers
# -----------------------------
REQUIRED_UIO_COLS = ["CBSA", "Forecast Year", "Vehicle Age", "Calibrated Retained UIO Rounded"]
REQUIRED_VMT_COLS = ["Annual VMT", "VMT Probability"]
PRODUCT_COL = "Product Category"


def read_uploaded_csv(upload, required_cols=None) -> pd.DataFrame:
    if upload is None:
        return pd.DataFrame()
    df = pd.read_csv(upload)
    df.columns = [str(c).strip() for c in df.columns]
    if required_cols:
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
    return df


def clean_numeric(series: pd.Series) -> pd.Series:
    """Converts values like '12,000', '15%', '$1,000' to numeric where possible."""
    if pd.api.types.is_numeric_dtype(series):
        return series
    return (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("$", "", regex=False)
        .str.replace("%", "", regex=False)
        .str.strip()
        .replace({"": np.nan, "nan": np.nan, "None": np.nan})
        .pipe(pd.to_numeric, errors="coerce")
    )


def normalize_probability(series: pd.Series) -> pd.Series:
    s = clean_numeric(series)
    # If probabilities were entered as 15, 25, 40, 20, convert to .15, .25, .40, .20
    if s.dropna().max() > 1:
        s = s / 100
    return s


def normalize_rate_table(df: pd.DataFrame, value_name: str) -> pd.DataFrame:
    """Converts Product Category x mileage band wide table into long form."""
    df = df.copy()
    if PRODUCT_COL not in df.columns:
        raise ValueError(f"Missing required column: {PRODUCT_COL}")

    mileage_cols = [c for c in df.columns if c != PRODUCT_COL]
    long_df = df.melt(
        id_vars=[PRODUCT_COL],
        value_vars=mileage_cols,
        var_name="Mileage Band",
        value_name=value_name
    )
    long_df[PRODUCT_COL] = long_df[PRODUCT_COL].astype(str).str.strip()
    long_df["Mileage Band"] = long_df["Mileage Band"].astype(str).str.strip()
    long_df[value_name] = clean_numeric(long_df[value_name])

    # Incidence rates may be provided as percent-like whole numbers
    if value_name == "Incidence Rate" and long_df[value_name].dropna().max() > 1:
        long_df[value_name] = long_df[value_name] / 100

    return long_df


def parse_mileage_band(label: str) -> Optional[Tuple[int, int]]:
    """
    Parses labels like:
    '0 To 9,999'
    '100,000 To 124,999'
    """
    if not isinstance(label, str):
        return None
    nums = re.findall(r"\d[\d,]*", label)
    if len(nums) < 2:
        return None
    lo = int(nums[0].replace(",", ""))
    hi = int(nums[1].replace(",", ""))
    return lo, hi


def build_mileage_bands_from_headers(headers) -> pd.DataFrame:
    rows = []
    for h in headers:
        parsed = parse_mileage_band(str(h))
        if parsed:
            rows.append({"Min Miles": parsed[0], "Max Miles": parsed[1], "Mileage Band": str(h).strip()})
    out = pd.DataFrame(rows).drop_duplicates()
    if out.empty:
        raise ValueError("No mileage-band headers could be parsed. Expected headers like '0 To 9,999'.")
    out = out.sort_values("Min Miles").reset_index(drop=True)
    return out


def assign_mileage_band(miles: pd.Series, bands: pd.DataFrame) -> pd.Series:
    bins = list(bands["Min Miles"]) + [bands["Max Miles"].iloc[-1] + 1]
    labels = list(bands["Mileage Band"])
    return pd.cut(miles, bins=bins, labels=labels, right=False, include_lowest=True).astype("object").fillna("Above Max Mileage")


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def dataframe_to_excel_bytes(sheets: dict) -> bytes:
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="xlsxwriter") as writer:
        for name, df in sheets.items():
            safe_name = name[:31]
            df.to_excel(writer, index=False, sheet_name=safe_name)
            worksheet = writer.sheets[safe_name]
            for idx, col in enumerate(df.columns):
                width = min(max(len(str(col)) + 2, 12), 40)
                worksheet.set_column(idx, idx, width)
    return output.getvalue()


# -----------------------------
# Sidebar inputs
# -----------------------------
st.sidebar.header("Model Inputs")

age0_factor = st.sidebar.slider(
    "Age 0 mileage factor",
    min_value=0.0,
    max_value=1.0,
    value=0.5,
    step=0.05,
    help="Age 0 vehicles usually have a partial year of mileage. 0.5 means half of annual VMT."
)

include_cbsa_output = st.sidebar.checkbox("Create CBSA-level output", value=True)
include_row_level_download = st.sidebar.checkbox(
    "Enable row-level demand download",
    value=True,
    help="This can be large if you have many CBSAs, years, and product categories."
)


# -----------------------------
# Uploads
# -----------------------------
st.subheader("1. Upload model files")

c1, c2 = st.columns(2)

with c1:
    uio_file = st.file_uploader(
        "UIO_Age_Summary.csv",
        type=["csv"],
        help="Required columns: CBSA, Forecast Year, Vehicle Age, Calibrated Retained UIO Rounded"
    )

    incidence_file = st.file_uploader(
        "Incidence_By_Mileage.csv",
        type=["csv"],
        help="Wide table: Product Category plus mileage-band columns."
    )

with c2:
    units_file = st.file_uploader(
        "Units_Per_Repair.csv",
        type=["csv"],
        help="Wide table: Product Category plus mileage-band columns."
    )

    vmt_file = st.file_uploader(
        "VMT_Distribution.csv",
        type=["csv"],
        help="Optional. Required columns: Annual VMT, VMT Probability"
    )


default_vmt = pd.DataFrame({
    "Annual VMT": [8000, 10000, 12000, 15000],
    "VMT Probability": [0.15, 0.25, 0.40, 0.20],
})

try:
    uio_df = read_uploaded_csv(uio_file, REQUIRED_UIO_COLS) if uio_file else pd.DataFrame()
    incidence_wide = read_uploaded_csv(incidence_file, [PRODUCT_COL]) if incidence_file else pd.DataFrame()
    units_wide = read_uploaded_csv(units_file, [PRODUCT_COL]) if units_file else pd.DataFrame()
    vmt_df = read_uploaded_csv(vmt_file, REQUIRED_VMT_COLS) if vmt_file else default_vmt.copy()
except Exception as e:
    st.error(str(e))
    st.stop()


# -----------------------------
# VMT assumptions editor
# -----------------------------
st.subheader("2. VMT assumptions")

st.write("Edit the probabilistic VMT assumptions below. Probabilities can be entered as decimals or percents, but must sum to 100%.")

vmt_edit = st.data_editor(
    vmt_df,
    use_container_width=True,
    num_rows="dynamic",
    column_config={
        "Annual VMT": st.column_config.NumberColumn("Annual VMT", min_value=0, step=500),
        "VMT Probability": st.column_config.NumberColumn("VMT Probability", min_value=0.0, max_value=1.0, step=0.01, format="%.2f"),
    }
)

vmt_edit["Annual VMT"] = clean_numeric(vmt_edit["Annual VMT"])
vmt_edit["VMT Probability"] = normalize_probability(vmt_edit["VMT Probability"])
vmt_edit = vmt_edit.dropna(subset=["Annual VMT", "VMT Probability"])
prob_sum = vmt_edit["VMT Probability"].sum()

if len(vmt_edit) == 0:
    st.warning("Enter at least one VMT assumption.")
    st.stop()

if not np.isclose(prob_sum, 1.0, atol=0.0001):
    st.warning(f"VMT probabilities currently sum to {prob_sum:.2%}. Adjust them to equal 100%.")
    st.stop()


# -----------------------------
# Run model
# -----------------------------
st.subheader("3. Run forecast")

if not uio_df.empty and not incidence_wide.empty and not units_wide.empty:
    run_model = st.button("Run demand forecast", type="primary")
else:
    st.info("Upload UIO, incidence, and units-per-repair CSVs to run the model.")
    run_model = False


if run_model:
    with st.spinner("Calculating demand forecast..."):
        # Clean UIO
        uio = uio_df.copy()
        uio["Vehicle Age"] = clean_numeric(uio["Vehicle Age"]).astype("Int64")
        uio["Forecast Year"] = clean_numeric(uio["Forecast Year"]).astype("Int64")
        uio["UIO"] = clean_numeric(uio["Calibrated Retained UIO Rounded"]).fillna(0)

        uio = uio.dropna(subset=["Vehicle Age", "Forecast Year"])
        uio["Vehicle Age"] = uio["Vehicle Age"].astype(int)
        uio["Forecast Year"] = uio["Forecast Year"].astype(int)
        uio["CBSA"] = uio["CBSA"].astype(str).str.strip()

        # Build mileage band table from incidence headers
        incidence_headers = [c for c in incidence_wide.columns if c != PRODUCT_COL]
        bands = build_mileage_bands_from_headers(incidence_headers)

        # Long rate tables
        inc_long = normalize_rate_table(incidence_wide, "Incidence Rate")
        units_long = normalize_rate_table(units_wide, "Units Per Repair")

        # Basic header consistency check
        inc_bands = set(inc_long["Mileage Band"].unique())
        unit_bands = set(units_long["Mileage Band"].unique())
        missing_in_units = sorted(inc_bands - unit_bands)
        if missing_in_units:
            st.error(f"Units_Per_Repair is missing mileage bands found in incidence table: {missing_in_units}")
            st.stop()

        # Age x VMT bridge
        ages = pd.DataFrame({"Vehicle Age": sorted(uio["Vehicle Age"].dropna().unique())})
        ages["_key"] = 1
        vmt = vmt_edit.copy()
        vmt["_key"] = 1

        age_vmt = ages.merge(vmt, on="_key").drop(columns="_key")
        age_vmt["Cumulative Miles"] = np.where(
            age_vmt["Vehicle Age"] == 0,
            age_vmt["Annual VMT"] * age0_factor,
            (age_vmt["Vehicle Age"] + age0_factor) * age_vmt["Annual VMT"]
        )
        age_vmt["Mileage Band"] = assign_mileage_band(age_vmt["Cumulative Miles"], bands)

        if (age_vmt["Mileage Band"] == "Above Max Mileage").any():
            st.warning("Some age/VMT outcomes are above the maximum mileage band. These rows will not receive rates.")

        # Product x Age/VMT
        products = pd.DataFrame({PRODUCT_COL: sorted(incidence_wide[PRODUCT_COL].astype(str).str.strip().unique())})
        products["_key"] = 1
        age_vmt["_key"] = 1
        age_product_vmt = age_vmt.merge(products, on="_key").drop(columns="_key")

        # Join incidence and units
        rate_bridge = (
            age_product_vmt
            .merge(inc_long, on=[PRODUCT_COL, "Mileage Band"], how="left")
            .merge(units_long, on=[PRODUCT_COL, "Mileage Band"], how="left")
        )

        missing_rates = rate_bridge["Incidence Rate"].isna().sum()
        missing_units = rate_bridge["Units Per Repair"].isna().sum()

        if missing_rates > 0 or missing_units > 0:
            st.error(
                f"Missing rate data. Missing incidence rows: {missing_rates:,}. Missing unit rows: {missing_units:,}. "
                "Check product category and mileage-band alignment across files."
            )
            st.stop()

        # Weighted rates by age/product
        rate_bridge["Weighted Incident Rate Component"] = (
            rate_bridge["VMT Probability"] * rate_bridge["Incidence Rate"]
        )
        rate_bridge["Weighted Piece Rate Component"] = (
            rate_bridge["VMT Probability"] * rate_bridge["Incidence Rate"] * rate_bridge["Units Per Repair"]
        )

        age_product_rates = (
            rate_bridge
            .groupby(["Vehicle Age", PRODUCT_COL], as_index=False)
            .agg(
                Weighted_Incident_Rate=("Weighted Incident Rate Component", "sum"),
                Weighted_Piece_Rate=("Weighted Piece Rate Component", "sum")
            )
        )

        # Final demand: UIO x Product via merge on Vehicle Age
        demand = uio.merge(age_product_rates, on="Vehicle Age", how="left")
        demand["Forecast Incidents"] = demand["UIO"] * demand["Weighted_Incident_Rate"]
        demand["Forecast Piece Demand"] = demand["UIO"] * demand["Weighted_Piece_Rate"]

        keep_cols = [
            "CBSA",
            "Forecast Year",
            "Vehicle Age",
            PRODUCT_COL,
            "UIO",
            "Weighted_Incident_Rate",
            "Weighted_Piece_Rate",
            "Forecast Incidents",
            "Forecast Piece Demand"
        ]
        demand = demand[keep_cols]

        output_year_product = (
            demand
            .groupby(["Forecast Year", PRODUCT_COL], as_index=False)
            .agg(
                Forecast_Incidents=("Forecast Incidents", "sum"),
                Forecast_Piece_Demand=("Forecast Piece Demand", "sum")
            )
        )

        output_age_product = (
            demand
            .groupby(["Vehicle Age", PRODUCT_COL], as_index=False)
            .agg(
                Forecast_Incidents=("Forecast Incidents", "sum"),
                Forecast_Piece_Demand=("Forecast Piece Demand", "sum")
            )
        )

        output_cbsa = pd.DataFrame()
        if include_cbsa_output:
            output_cbsa = (
                demand
                .groupby(["CBSA", "Forecast Year", PRODUCT_COL], as_index=False)
                .agg(
                    Forecast_Incidents=("Forecast Incidents", "sum"),
                    Forecast_Piece_Demand=("Forecast Piece Demand", "sum")
                )
            )

    st.success("Demand forecast complete.")

    # -----------------------------
    # Summary metrics
    # -----------------------------
    st.subheader("4. Results")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("UIO Rows", f"{len(uio):,}")
    m2.metric("Product Categories", f"{products[PRODUCT_COL].nunique():,}")
    m3.metric("Demand Rows", f"{len(demand):,}")
    m4.metric("Total Piece Demand", f"{demand['Forecast Piece Demand'].sum():,.0f}")

    st.markdown("### Demand by Forecast Year and Product Category")
    st.dataframe(output_year_product.head(1000), use_container_width=True)

    st.markdown("### Age × Product Weighted Rates")
    st.dataframe(age_product_rates.head(1000), use_container_width=True)

    # -----------------------------
    # Downloads
    # -----------------------------
    st.subheader("5. Downloads")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.download_button(
            "Download year/product demand CSV",
            data=dataframe_to_csv_bytes(output_year_product),
            file_name="demand_by_year_product.csv",
            mime="text/csv"
        )

    with c2:
        st.download_button(
            "Download age/product rates CSV",
            data=dataframe_to_csv_bytes(age_product_rates),
            file_name="age_product_weighted_rates.csv",
            mime="text/csv"
        )

    with c3:
        sheets = {
            "Demand_Year_Product": output_year_product,
            "Age_Product_Rates": age_product_rates,
            "Age_VMT_Bridge": age_vmt,
        }
        if include_cbsa_output and not output_cbsa.empty:
            sheets["Demand_CBSA"] = output_cbsa

        st.download_button(
            "Download Excel outputs",
            data=dataframe_to_excel_bytes(sheets),
            file_name="demand_forecast_outputs.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

    if include_row_level_download:
        st.download_button(
            "Download row-level demand CSV",
            data=dataframe_to_csv_bytes(demand),
            file_name="row_level_demand_forecast.csv",
            mime="text/csv"
        )

    if include_cbsa_output and not output_cbsa.empty:
        st.markdown("### CBSA-level output preview")
        st.dataframe(output_cbsa.head(1000), use_container_width=True)

else:
    st.subheader("Expected CSV templates")
    st.markdown("""
Upload the following files:

1. `UIO_Age_Summary.csv`
2. `Incidence_By_Mileage.csv`
3. `Units_Per_Repair.csv`
4. `VMT_Distribution.csv`, optional because the app has editable defaults

The incidence and units tables should both be wide tables with `Product Category` as the first column and matching mileage-band headers.
""")
