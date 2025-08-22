# app.py
import math
from typing import List, Tuple, Dict

import numpy as np
import pandas as pd
import streamlit as st
import altair as alt

# --- Page setup ---
st.set_page_config(page_title="Indexed Benefit vs Real Value", page_icon="📈", layout="centered")

st.title("📈 Indexed Benefit vs. Real Value (10-Year Projection)")
st.caption(
    "Compute the path of a benefit indexed to **stated** inflation and its **real** value "
    "after deflating by **actual** inflation."
)

HORIZON = 10  # years beyond t0 (we include t0, so 11 rows total)


# --- Parsing helpers ---
def parse_rate_token(tok: str) -> float:
    """
    Accepts: '3', '3%', '0.03', '0.03%', '   2.5  ', etc.
    Returns decimal (e.g., 0.03 for 3%). np.nan if invalid.
    """
    if tok is None:
        return math.nan
    s = str(tok).strip().replace("%", "")
    if s == "":
        return math.nan
    try:
        v = float(s)
    except ValueError:
        return math.nan
    # Interpret >=1 as percent (e.g., 3 -> 0.03), <1 as decimal (0.03 -> 0.03)
    return v / 100.0 if v >= 1 else v


def parse_rates(raw: str, horizon: int) -> Tuple[bool, List[float], str]:
    """Return (ok, values, error). Values is length==horizon or empty if !ok."""
    if raw is None or str(raw).strip() == "":
        return False, [], "Missing value."
    s = str(raw).strip()

    if "," in s:
        parts = [p.strip() for p in s.split(",") if p.strip() != ""]
        if len(parts) != horizon:
            return False, [], f"Expected {horizon} comma-separated values; got {len(parts)}."
        vals = [parse_rate_token(x) for x in parts]
        bad_at = next((i for i, v in enumerate(vals) if not math.isfinite(v)), -1)
        if bad_at != -1:
            return False, [], f"Invalid rate at position {bad_at + 1}."
        return True, vals, ""
    else:
        v = parse_rate_token(s)
        if not math.isfinite(v):
            return False, [], "Invalid number or format."
        return True, [v] * horizon, ""


# --- Core calculation ---
def compute_series(
    start_benefit: float, stated: List[float], actual: List[float], start_year: int, horizon: int
) -> pd.DataFrame:
    """
    benefit(t)   = benefit(t-1) * (1 + stated_inflation[t])
    real(t)      = benefit(t) / prod_{i=t0..t} (1 + actual_inflation[i])
    where arrays 'stated' and 'actual' are length=horizon and index years t0+1..t0+horizon
    """
    years = [start_year + k for k in range(horizon + 1)]
    nominal = np.zeros(horizon + 1, dtype=float)
    real = np.zeros(horizon + 1, dtype=float)

    nominal[0] = start_benefit
    real[0] = start_benefit  # deflator exponent is 0 at t0

    # cumulative actual inflation factors: cum[k] = Π_{i=0..k-1} (1+actual[i]); cum[0]=1
    cum_actual = np.ones(horizon + 1, dtype=float)
    for k in range(1, horizon + 1):
        cum_actual[k] = cum_actual[k - 1] * (1.0 + actual[k - 1])

    for k in range(1, horizon + 1):
        nominal[k] = nominal[k - 1] * (1.0 + stated[k - 1])
        real[k] = nominal[k] / cum_actual[k]

    df = pd.DataFrame(
        {
            "Year": years,
            "Indexed Benefit (Nominal)": nominal,
            "Real Value (t₀ dollars)": real,
        }
    )
    return df


# --- Sidebar instructions ---
with st.sidebar:
    st.subheader("How to enter rates")
    st.markdown(
        f"""
- Enter a **single** number (e.g., `3` or `0.03`) to apply the same rate each year.
- Or enter **{HORIZON} comma-separated** numbers to vary by year (e.g., `3,3,3,2.5,...`).
- Values `≥ 1` are interpreted as percentages (e.g., `3` → 3%); values `< 1` are decimals.
        """
    )
    st.markdown("---")
    st.markdown("Made with Streamlit + Altair.")


# --- Input form (submit button explicitly triggers compute) ---
with st.form("inputs"):
    c1, c2 = st.columns(2)
    with c1:
        start_year = st.number_input("Starting Year (t₀)", value=2025, step=1, format="%d")
    with c2:
        start_benefit = st.number_input("Starting Benefit at t₀", value=10000.0, min_value=0.0, step=100.0)

    stated_raw = st.text_input(
        "Stated Inflation",
        value="3",
        help="Single rate or a list of 10 values. Accepts % or decimals.",
        placeholder="e.g., 3   OR   3,3,3,2.5,2.3,2.2,2.1,2.1,2.0,2.0",
    )

    actual_raw = st.text_input(
        "Actual Inflation",
        value="2.5",
        help="Single rate or a list of 10 values. Accepts % or decimals.",
        placeholder="e.g., 2.5   OR   3,1.7,2.2,4.0,2.1,1.8,2.0,2.0,2.0,2.0",
    )

    submitted = st.form_submit_button("🔄 Draw / Update Chart")

# --- Validation + compute when submitted ---
if submitted:
    # Base validation
    errors: Dict[str, str] = {}
    if not isinstance(start_year, int) or start_year < 0 or start_year > 9999:
        errors["start_year"] = "Please enter a valid calendar year (e.g., 2025)."
    if not math.isfinite(start_benefit) or start_benefit <= 0:
        errors["start_benefit"] = "Starting benefit must be a positive number."

    ok_stated, stated_vals, err_stated = parse_rates(stated_raw, HORIZON)
    ok_actual, actual_vals, err_actual = parse_rates(actual_raw, HORIZON)

    if not ok_stated:
        errors["stated"] = f"Stated inflation: {err_stated}"
    if not ok_actual:
        errors["actual"] = f"Actual inflation: {err_actual}"

    if errors:
        for msg in errors.values():
            st.error(msg)
        st.stop()

    # Compute
    df = compute_series(start_benefit, stated_vals, actual_vals, start_year, HORIZON)

    # Chart with Altair
    df_long = df.melt(id_vars="Year", var_name="Series", value_name="Value")
    line = (
        alt.Chart(df_long)
        .mark_line(point=True)
        .encode(
            x=alt.X("Year:O", title="Year"),
            y=alt.Y("Value:Q", title="Amount"),
            color=alt.Color("Series:N", legend=alt.Legend(title="")),
            tooltip=["Year", "Series", alt.Tooltip("Value:Q", format=",.2f")],
        )
        .properties(height=380)
    )
    st.altair_chart(line, use_container_width=True)

    # Table + CSV download
    st.subheader("Values Table")
    st.dataframe(
        df.style.format(precision=2, thousands=","),
        use_container_width=True,
        hide_index=True,
    )

    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download CSV",
        data=csv,
        file_name="indexed_vs_real_benefit.csv",
        mime="text/csv",
    )

    # Notes
    st.caption(
        "Formulas:  \n"
        r"• Nominal: $B_t = B_{t-1}\cdot(1+\text{stated}_t)$  \n"
        r"• Real: $R_t = \dfrac{B_t}{\prod_{i=t_0}^{t}(1+\text{actual}_i)}$"
    )
else:
    st.info("Fill in the inputs and click **Draw / Update Chart** to compute.")
