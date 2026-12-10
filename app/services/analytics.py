from __future__ import annotations

import json
from datetime import datetime, timedelta

import altair as alt
import galah
import numpy as np
import pandas as pd
import pydeck as pdk
import requests
import streamlit as st
from scipy.stats import spearmanr
from sklearn.cluster import DBSCAN


from .weather import LOCAL_TZ, get_daily_weather

MIN_DAYS_FOR_STATS = 30
MIN_SIGHTINGS_FOR_STATS = 20
MIN_DAYS_PER_BAND = 5
ARCHIVE_LAG_DAYS = 7
RAINY_DAY_MM = 1.0
TEMP_BAND_EDGES = [10, 15, 20, 25, 30, 35]
TEMP_BAND_LABELS = ["Under 10 °C", "10-15 °C", "15-20 °C", "20-25 °C", "25-30 °C", "30-35 °C", "Over 35 °C"]
RAIN_ORDER = ["Dry (0 mm)", "Under 1 mm", "1-5 mm", "5-25 mm", "25-50 mm", "Over 50 mm"]

def rain_bucket(mm: float) -> str:
    """Group a daily rainfall total into bands (dry / trace / light ... heavy)."""
    if mm == 0:
        return RAIN_ORDER[0]
    if mm < 1:
        return RAIN_ORDER[1]
    if mm < 5:
        return RAIN_ORDER[2]
    if mm < 25:
        return RAIN_ORDER[3]
    if mm < 50:
        return RAIN_ORDER[4]
    return RAIN_ORDER[5]


def temp_band(t: float) -> str:
    """Group a daily maximum temperature into a 5 °C band."""
    return TEMP_BAND_LABELS[int(np.searchsorted(TEMP_BAND_EDGES, t, side="right"))]


def daily_sighting_counts(sightings: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """Sightings per local calendar day from start to end inclusive, with 0 for days with none."""
    local_day = sightings["date"].dt.tz_convert(LOCAL_TZ).dt.tz_localize(None).dt.normalize()
    counts = local_day.value_counts()
    all_days = pd.date_range(start, end, freq="D")
    return counts.reindex(all_days, fill_value=0).rename_axis("date").rename("sightings")


def build_daily_dataset(sightings: pd.DataFrame, start_year: int, fetch_weather) -> pd.DataFrame:
    """
    One row per day: the number of sightings that day plus that day's weather.

    Weather comes from a single request at the middle of the sightings
    (fetch_weather is passed in so this can be tested without the network).
    The window runs from 1 Jan of start_year to the last sighting, but stops
    a week short of today because the weather archive lags behind.
    """
    columns = ["date", "sightings", "temp_max", "rain_mm"]
    if sightings.empty:
        return pd.DataFrame(columns=columns)

    start = pd.Timestamp(year=start_year, month=1, day=1)
    local_time = sightings["date"].dt.tz_convert(LOCAL_TZ).dt.tz_localize(None)
    latest = local_time.max().normalize()
    newest_usable = pd.Timestamp.now(tz=LOCAL_TZ).tz_localize(None).normalize() - pd.Timedelta(days=ARCHIVE_LAG_DAYS)
    end = min(latest, newest_usable)
    if end <= start:
        return pd.DataFrame(columns=columns)

    # Only sightings inside the window count, and only they decide where the weather is taken from.
    in_window = sightings[(local_time >= start) & (local_time < end + pd.Timedelta(days=1))]
    if in_window.empty:
        return pd.DataFrame(columns=columns)

    counts = daily_sighting_counts(in_window, start, end).reset_index()
    weather = fetch_weather(
        round(float(in_window["lat"].median()), 2),
        round(float(in_window["lon"].median()), 2),
        start.strftime("%Y-%m-%d"),
        end.strftime("%Y-%m-%d"),
    )
    if weather.empty:
        return pd.DataFrame(columns=columns)
    return counts.merge(weather, on="date", how="inner")


def band_rates(daily: pd.DataFrame, value_col: str, band_func, order: list) -> pd.DataFrame:
    """
    For each weather band: the number of days that fell in it, the sightings on
    those days, and the average sightings per day.

    Dividing by the days in each band is the key step. Most days are mild, so a
    plain count of sightings per band mostly shows which weather is common, not
    which weather the bird prefers. Bands with fewer than MIN_DAYS_PER_BAND days
    get no rate, because there is too little data to trust it.
    """
    banded = daily.assign(band=daily[value_col].apply(band_func))
    table = banded.groupby("band").agg(days=("sightings", "size"), sightings=("sightings", "sum"))
    table = table.reindex(order)
    table["days"] = table["days"].fillna(0).astype(int)
    table["sightings"] = table["sightings"].fillna(0).astype(int)
    table["per_day"] = table["sightings"] / table["days"].where(table["days"] > 0)
    table.loc[table["days"] < MIN_DAYS_PER_BAND, "per_day"] = np.nan
    return table.rename_axis("band").reset_index()


def correlation_stats(daily: pd.DataFrame, value_col: str):
    """
    Spearman rank correlation between a weather column and daily sightings.
    Returns (rho, p), or None if there isn't enough data or variation to say anything.
    """
    if len(daily) < MIN_DAYS_FOR_STATS or daily["sightings"].sum() < MIN_SIGHTINGS_FOR_STATS:
        return None
    if daily["sightings"].nunique() < 2 or daily[value_col].nunique() < 2:
        return None
    rho, p = spearmanr(daily[value_col], daily["sightings"])
    if np.isnan(rho):
        return None
    return float(rho), float(p)


def typical_conditions(daily: pd.DataFrame):
    """
    Average weather on the days the bird was recorded (each sighting counts once),
    next to the average over every day in the period. None if there are no sightings.
    """
    sightings = daily["sightings"]
    total = sightings.sum()
    if total == 0:
        return None
    return {
        "temp_when_recorded": float((daily["temp_max"] * sightings).sum() / total),
        "temp_all_days": float(daily["temp_max"].mean()),
        "rain_when_recorded": float((daily["rain_mm"] * sightings).sum() / total),
        "rain_all_days": float(daily["rain_mm"].mean()),
    }


def rate_text(x: float) -> str:
    """Format a sightings-per-day rate: 2 decimals for small values, 1 otherwise."""
    return f"{x:.1f}" if x >= 1 else f"{x:.2f}"


def comparison_text(recorded: float, baseline: float, unit: str, higher: str, lower: str) -> str:
    """
    Plain-English comparison with the average day, e.g. '2.4 °C cooler than the average day (19.7 °C)'.
    The gap is worked out from the rounded numbers so it always matches the figures on screen.
    """
    recorded, baseline = round(recorded, 1), round(baseline, 1)
    gap = recorded - baseline
    if round(gap, 1) == 0:
        return f"About the same as the average day ({baseline:.1f} {unit})"
    word = higher if gap > 0 else lower
    return f"{abs(gap):.1f} {unit} {word} than the average day ({baseline:.1f} {unit})"


def temperature_insight(daily: pd.DataFrame) -> str:
    """
    One plain-English sentence about temperature. The correlation statistics decide
    the wording (and whether to claim a pattern at all) but are never shown.
    """
    result = correlation_stats(daily, "temp_max")
    if result is None:
        return "Not enough data to say whether temperature makes a difference to when this bird is recorded."
    rho, p = result
    if abs(rho) < 0.1 or p >= 0.05:
        return "No clear link with temperature: this bird is recorded about as often on cool days as on hot ones."

    amount = "slightly" if abs(rho) < 0.3 else "noticeably" if abs(rho) < 0.5 else "much"
    warmer = rho > 0
    sentence = f"Recorded {amount} more often on {'warmer' if warmer else 'cooler'} days"

    # Name the busiest temperature band, but only if it agrees with the direction claimed.
    table = band_rates(daily, "temp_max", temp_band, TEMP_BAND_LABELS).dropna(subset=["per_day"])
    if not table.empty:
        peak_pos = int(np.argmax(table["per_day"].to_numpy()))
        middle = (len(table) - 1) / 2
        if (warmer and peak_pos >= middle) or (not warmer and peak_pos <= middle):
            peak = table.iloc[peak_pos]
            band = peak["band"][0].lower() + peak["band"][1:]
            sentence += (
                f", most of all on days with a high of {band} "
                f"({rate_text(peak['per_day'])} sightings per day, against "
                f"{rate_text(daily['sightings'].mean())} on an average day)"
            )
    return sentence + "."


def rainfall_insight(daily: pd.DataFrame) -> str:
    """One plain-English sentence comparing rainy days with drier ones (statistics hidden)."""
    result = correlation_stats(daily, "rain_mm")
    if result is None:
        return "Not enough data to say whether rain makes a difference to when this bird is recorded."
    rainy = daily[daily["rain_mm"] >= RAINY_DAY_MM]
    drier = daily[daily["rain_mm"] < RAINY_DAY_MM]
    if len(rainy) < MIN_DAYS_PER_BAND or len(drier) < MIN_DAYS_PER_BAND:
        return "Too few rainy (or drier) days in this period to compare."

    rainy_rate, drier_rate = rainy["sightings"].mean(), drier["sightings"].mean()
    rho, p = result
    # Never claim a direction the plain averages contradict.
    if abs(rho) < 0.1 or p >= 0.05 or (rainy_rate > drier_rate) != (rho > 0):
        return "No clear link with rain: this bird is recorded about as often on rainy days as on dry ones."
    direction = "more" if rainy_rate > drier_rate else "less"
    return (
        f"Recorded {direction} often on rainy days ({RAINY_DAY_MM:g} mm or more): "
        f"{rate_text(rainy_rate)} sightings per day, against {rate_text(drier_rate)} "
        f"on days with less than {RAINY_DAY_MM:g} mm."
    )


def rate_bar_chart(table: pd.DataFrame, x_title: str, overall_rate: float):
    """Average sightings per day in each weather band, with the all-days average as a dashed line."""
    shown = table.dropna(subset=["per_day"])
    bars = alt.Chart(shown).mark_bar(color="#ff6b21").encode(
        x=alt.X("band:N", sort=None, title=x_title, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("per_day:Q", title="Average sightings per day"),
        tooltip=[
            alt.Tooltip("band:N", title=x_title),
            alt.Tooltip("per_day:Q", title="Sightings per day", format=".2f"),
            alt.Tooltip("days:Q", title="Days in this band"),
            alt.Tooltip("sightings:Q", title="Total sightings"),
        ],
    )
    average = alt.Chart(pd.DataFrame({"average": [overall_rate]})).mark_rule(
        color="#111111", strokeDash=[6, 4], size=2
    ).encode(y="average:Q")
    st.altair_chart(bars + average)


def scatter_chart(daily: pd.DataFrame, value_col: str, x_title: str):
    """One dot per day (weather against sightings that day) with a smoothed trend line."""
    base = alt.Chart(daily[[value_col, "sightings"]]).encode(
        x=alt.X(f"{value_col}:Q", title=x_title),
        y=alt.Y("sightings:Q", title="Sightings that day"),
    )
    points = base.mark_circle(color="#ff6b21", opacity=0.35, size=45)
    trend = base.transform_loess(value_col, "sightings", bandwidth=0.6).mark_line(color="#73c2fb", size=3)
    with alt.data_transformers.disable_max_rows():
        st.altair_chart(points + trend)


def render_correlation_results(daily: pd.DataFrame):
    """Draw the correlation results for one species from a daily table (see build_daily_dataset)."""
    total_sightings = int(daily["sightings"].sum())
    overall_rate = daily["sightings"].mean()

    if len(daily) < MIN_DAYS_FOR_STATS or total_sightings < MIN_SIGHTINGS_FOR_STATS:
        st.warning(
            f"Only {total_sightings} sightings across {len(daily)} days, which is too little "
            "to measure a relationship. Try an earlier start year, or a species that is "
            "recorded more often."
        )
        return

    typical = typical_conditions(daily)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Days analysed", f"{len(daily):,}")
    m2.metric("Sightings", f"{total_sightings:,}")
    m3.metric(
        "Avg max temperature", f"{typical['temp_when_recorded']:.1f} °C",
        help="Average daily maximum on the days this bird was recorded, counting each sighting once. "
             "The line underneath compares it with the average across every day in the period.",
    )
    m3.caption(comparison_text(typical["temp_when_recorded"], typical["temp_all_days"], "°C", "warmer", "cooler"))
    m4.metric(
        "Avg daily rainfall", f"{typical['rain_when_recorded']:.1f} mm",
        help="Average daily rainfall on the days this bird was recorded, counting each sighting once. "
             "The line underneath compares it with the average across every day in the period.",
    )
    m4.caption(comparison_text(typical["rain_when_recorded"], typical["rain_all_days"], "mm", "wetter", "drier"))

    st.subheader("What the data suggests")
    st.markdown(f"- {temperature_insight(daily)}\n- {rainfall_insight(daily)}")

    st.subheader("How often is it recorded in different weather?")
    st.caption(
        "Average sightings per day in each band. The dashed line is the average across all days, "
        "so bars well above it mean the bird is recorded more than usual in that weather. "
        f"Bands with fewer than {MIN_DAYS_PER_BAND} days are hidden."
    )
    left, right = st.columns(2)
    with left:
        temp_table = band_rates(daily, "temp_max", temp_band, TEMP_BAND_LABELS)
        if temp_table["per_day"].notna().any():
            rate_bar_chart(temp_table, "Maximum temperature", overall_rate)
        else:
            st.info("Not enough days in any temperature band.")
    with right:
        rain_table = band_rates(daily, "rain_mm", rain_bucket, RAIN_ORDER)
        if rain_table["per_day"].notna().any():
            rate_bar_chart(rain_table, "Daily rainfall", overall_rate)
        else:
            st.info("Not enough days in any rainfall band.")

    st.subheader("Day by day")
    choice = st.radio(
        "Compare sightings against", ["Maximum temperature", "Daily rainfall"],
        horizontal=True, key="corr-scatter-choice",
    )
    if choice == "Maximum temperature":
        scatter_chart(daily, "temp_max", "Maximum temperature (°C)")
    else:
        scatter_chart(daily, "rain_mm", "Daily rainfall (mm)")

    with st.expander("View the daily data"):
        st.dataframe(daily.assign(date=daily["date"].dt.strftime("%Y-%m-%d")))

    st.caption(
        "This shows association, not cause. Sightings are citizen-science records, so a day with "
        "none may simply mean nobody was looking, and people also tend to go birdwatching in "
        "pleasant weather, which can create a relationship on its own. Weather is modelled "
        "(Open-Meteo reanalysis) at one point near the middle of the sightings, so it only "
        "approximates conditions across Victoria."
    )

