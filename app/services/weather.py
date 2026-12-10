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


LOCAL_TZ = "Australia/Melbourne"

open_meteo_url = "https://archive-api.open-meteo.com/v1/archive"
open_meteo_docs_url = "https://open-meteo.com/en/docs/historical-weather-api"

@st.cache_data(ttl=86400, show_spinner=False)

def get_weather(lat: float, lon: float, date: str):
    """
    Fetch one day's hourly temperature and rainfall for a particular location.
    Lat/lon are rounded so nearby same-day sightings reuse the cached result, instead of making a fresh request each time.
    """
    try:
        response = requests.get(
            open_meteo_url,
            params = {
                "latitude": round(lat, 4),
                "longitude": round(lon, 4),
                "start_date": date,
                "end_date": date,
                "hourly": "temperature_2m,precipitation",
                "timezone": "auto",
            },
            timeout = 10
        )

        response.raise_for_status()

        hourly = response.json().get("hourly", {})

        return {
            "time": hourly.get("time", []),
            "temperature_2m": hourly.get("temperature_2m", []),
            "precipitation": hourly.get("precipitation", []),
        }
    
    except (requests.RequestException, ValueError, KeyError):
        return {"time": [], "temperature_2m": [], "precipitation": []}


def open_meteo_link(lat: float, lon: float, date: str) -> str:
    """
    Capture the link to Open-Meteo used for a sighting's weather data.
    """
    return (
        f"{open_meteo_docs_url}"
        f"?latitude={round(lat, 4)}&longitude={round(lon, 4)}"
        f"&start_date={date}&end_date={date}"
        f"&hourly=temperature_2m,precipitation&timezone=auto"
    )


def closest_hour_value(hourly: dict, target: pd.Timestamp, key:str):
    """
    Find the hourly weather value closest to the sighting time.
    """
    times = hourly.get("time", [])
    values = hourly.get(key, [])

    if not times or not values:
        return None

    target_naive = target.tz_localize(None) if target.tzinfo else target

    weather_times = [pd.Timestamp(t) for t in times]

    diffs = [
        abs((weather_time - target_naive).total_seconds())
        for weather_time in weather_times]
    
    idx = min(range(len(diffs)), key=diffs.__getitem__)

    return values[idx]


@st.cache_data(ttl=86400, show_spinner=False)
def get_daily_weather(lat: float, lon: float, start_date: str, end_date: str) -> pd.DataFrame:
    """
    One Open-Meteo request covering a whole date range at a single point.
    Returns columns date, temp_max, rain_mm (empty if the request fails).
    Days with missing values (usually the newest days) are dropped.
    """
    empty = pd.DataFrame(columns=["date", "temp_max", "rain_mm"])
    try:
        response = requests.get(
            open_meteo_url,
            params={
                "latitude": round(lat, 2),
                "longitude": round(lon, 2),
                "start_date": start_date,
                "end_date": end_date,
                "daily": "temperature_2m_max,precipitation_sum",
                "timezone": LOCAL_TZ,
            },
            timeout=60,
        )
        response.raise_for_status()
        daily = response.json().get("daily", {})
        weather = pd.DataFrame({
            "date": pd.to_datetime(daily.get("time", [])),
            "temp_max": daily.get("temperature_2m_max", []),
            "rain_mm": daily.get("precipitation_sum", []),
        })
    except (requests.RequestException, ValueError, KeyError):
        return empty
    weather[["temp_max", "rain_mm"]] = weather[["temp_max", "rain_mm"]].apply(pd.to_numeric, errors="coerce")
    return weather.dropna(subset=["temp_max", "rain_mm"]).reset_index(drop=True)

