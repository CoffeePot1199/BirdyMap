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


EARTH_RADIUS_KM = 6371.0088

from .weather import closest_hour_value, get_weather, open_meteo_link

def render_sightings_map (sightings_df: pd.DataFrame):
    """
    Render sightings map.
    Weather added to selected sighting after the user clicks it.
    """
    # make copy to add ID to each sighting
    map_df = sightings_df.copy().reset_index(drop=True)

    # assign ID to each sighting
    map_df["sighting_id"] = map_df.index

    # format date and time for tooltip
    map_df["date_str"] = map_df["date"].dt.strftime("%d %b %Y")
    map_df["time_str"] = map_df["date"].dt.strftime("%H:%M")

    # WEATHER
    # default weather values for all sightings
    map_df["temperature"] = "Click and re-hover to load"
    map_df["rainfall"] = "Click and re-hover to load"

    # get currently selected sighting
    selected_id = st.session_state.get("selected_sighting_id")

    # get weather stored from previous click
    selected_weather = st.session_state.get("selected_weather")

    # only add weather to selected sighting
    if (
        selected_id is not None
        and selected_weather is not None
        and selected_id in map_df["sighting_id"].values
    ):
        selected_row = map_df["sighting_id"] == selected_id

        map_df.loc[selected_row, "temperature"] = selected_weather.get(
            "temperature_text",
            ""
        )

        map_df.loc[selected_row, "rainfall"] = selected_weather.get(
            "rainfall_text",
            ""
        )

    # map points
    points_layer = pdk.Layer(
        "ScatterplotLayer",
        data = map_df,
        id = "sightings",
        get_position = ["lon", "lat"],
        get_radius = 150,
        get_fill_color = [255, 107, 33, 220],
        get_line_color = [0, 0, 0, 200],
        line_width_min_pixels = 1,
        pickable = True,
        auto_highlight = True,
        )

    # centre map on sightings
    view_state = pdk.ViewState(
        latitude = map_df["lat"].mean(),
        longitude = map_df["lon"].mean(),
        zoom = 6,
    )

    # HOVER TOOLTIP
    tooltip = {
        "html": """
            <div style="
                font-family: Arial;
                padding: 8px;
                color: black;
            ">
                <b>Species:</b> {species}<br/>
                <b>Date:</b> {date_str}<br/>
                <b>Time:</b> {time_str}<br/>
                <b>Temperature:</b> {temperature}<br/>
                <b>Rainfall:</b> {rainfall}
            </div>
        """,
        "style": {
            "backgroundColor": "white",
            "color": "black",
            "fontSize": "14px",
            "padding": "10px",
        }
    }

    # create map
    deck = pdk.Deck(
        layers = [points_layer],
        initial_view_state = view_state,
        map_style = None,
        tooltip = tooltip,
    )

    # click selection
    event = st.pydeck_chart(
        deck,
        on_select = "rerun",
        selection_mode = "single-object",
        key = "sightings-map"
    )

    return map_df, event


def get_selected_sighting(map_df, event):
    if event is None:
        return None

    selection = event.selection
    if not selection:
        return None

    objects = selection.get("objects", {})
    if not objects:
        return None

    selected_objects = objects.get("sightings", [])
    if not selected_objects:
        return None

    selected_object = selected_objects[0]

    sighting_id = selected_object.get("sighting_id")
    if sighting_id is None:
        return None

    selected_rows = map_df[map_df["sighting_id"] == sighting_id]

    if selected_rows.empty:
        return None

    return selected_rows.iloc[0]


def load_selected_sighting_weather(map_df, event):
    """
    After the user clicks a sighting, fetch weather only for that sighting.
    """

    selected_sighting = get_selected_sighting(map_df, event)
    if selected_sighting is None:
        return

    sighting_id = int(selected_sighting["sighting_id"])

    # if weather already fetched for this sighting, no need to make another API request
    if(
        st.session_state.get("selected_sighting_id") == sighting_id
        and st.session_state.get("selected_weather") is not None
    ):
        return

    # get location and date/time
    lat = float(selected_sighting["lat"])
    lon = float(selected_sighting["lon"])
    timestamp = selected_sighting["date"]

    # format date for open-meteo
    day = timestamp.strftime("%Y-%m-%d")

    # GET WEATHER
    with st.status("Loading weather data...", expanded = True) as status:
        st.write("Fetching weather for this sighting...")

        weather = get_weather(lat, lon, day)

        status.update(
            label = "weather data loaded",
            state = "complete",
            expanded = False
        )
    
    # find closest hourly weather observation
    temperature = closest_hour_value(
        weather,
        timestamp,
        "temperature_2m"
    )

    rainfall = closest_hour_value(
        weather, 
        timestamp,
        "precipitation"
    )

    # format values
    if temperature is not None:
        temperature_text = f"{temperature:.1f} °C"
    else:
        temperature_text = "Unavailable"

    if rainfall is not None:
        rainfall_text = f"{rainfall:.1f} mm"
    else:
        rainfall_text = "Unavailable"

    # store selection and weather
    st.session_state["selected_sighting_id"] = sighting_id

    st.session_state["selected_weather"] = {
        "temperature_text": temperature_text,
        "rainfall_text": rainfall_text,
        "source_url": open_meteo_link(lat, lon, day),
    }

    # rereun so the map tooltip receives new weather values
    st.rerun()


def cluster_sightings(df: pd.DataFrame, radius_km: float = 2.0, min_samples: int = 1) -> pd.DataFrame:
    """
    Group nearby sightings into hotspots using DBSCAN (density-based clustering).
    Points within `radius_km` of each other (via haversine distance) join the same
    cluster. Returns one row per cluster: centroid location, sighting count, and
    the date range covered.
    """
    if df.empty:
        return pd.DataFrame(columns=["lat", "lon", "count", "first_date", "last_date", "cluster_id"])

    coords_rad = np.radians(df[["lat", "lon"]].to_numpy())
    eps_rad = radius_km / EARTH_RADIUS_KM

    labels = DBSCAN(eps=eps_rad, min_samples=min_samples, metric="haversine").fit_predict(coords_rad)

    work = df.copy()
    work["cluster"] = labels

    rows = []
    for cluster_key, group in work.groupby("cluster"):
        rows.append({
            "lat": group["lat"].mean(),
            "lon": group["lon"].mean(),
            "count": len(group),
            "first_date": group["date"].min(),
            "last_date": group["date"].max(),
        })
    clusters = pd.DataFrame(rows).sort_values("count", ascending=False).reset_index(drop=True)
    clusters["cluster_id"] = clusters.index
    return clusters


def hotspot_color(count: int, max_count: int):
    """Green (few sightings) -> yellow -> red (many), like eBird's hotspot intensity."""
    t = 0.0 if max_count <= 1 else (count - 1) / (max_count - 1)
    if t < 0.5:
        f = t / 0.5
        r = int(80 + f * (255 - 80))
        g = int(180 + f * (220 - 180))
        b = int(80 * (1 - f))
    else:
        f = (t - 0.5) / 0.5
        r = 255
        g = int(220 * (1 - f))
        b = 0
    return [r, g, b, 200]


def hotspot_radius(count: int, max_count: int, min_r=250, max_r=1800):
    if max_count <= 1:
        return min_r
    t = (count - 1) / (max_count - 1)
    return int(min_r + t * (max_r - min_r))


def render_hotspot_map(sightings_df: pd.DataFrame, radius_km: float, min_samples: int):
    """
    Render sightings grouped into hotspot clusters, sized and coloured by how
    many sightings fall in each one. Returns (clusters_df, event) so a click
    handler can look up which cluster was selected.
    """
    clusters = cluster_sightings(sightings_df, radius_km=radius_km, min_samples=min_samples)
    if clusters.empty:
        st.info("No sightings to cluster.")
        return clusters, None

    max_count = int(clusters["count"].max())
    clusters["color"] = clusters["count"].apply(lambda c: hotspot_color(c, max_count))
    clusters["radius"] = clusters["count"].apply(lambda c: hotspot_radius(c, max_count))
    clusters["label"] = clusters["count"].apply(
        lambda c: f"{c} sighting" if c == 1 else f"{c} sightings"
    )
    clusters["date_range"] = clusters.apply(
        lambda r: r["first_date"].strftime("%d %b %Y") if r["first_date"] == r["last_date"]
        else f'{r["first_date"].strftime("%d %b %Y")} - {r["last_date"].strftime("%d %b %Y")}',
        axis=1,
    )

    layer = pdk.Layer(
        "ScatterplotLayer",
        data=clusters,
        id="hotspots",
        get_position=["lon", "lat"],
        get_radius="radius",
        get_fill_color="color",
        get_line_color=[0, 0, 0, 180],
        line_width_min_pixels=1,
        pickable=True,
        auto_highlight=True,
    )

    view_state = pdk.ViewState(
        latitude=clusters["lat"].mean(),
        longitude=clusters["lon"].mean(),
        zoom=6,
    )

    tooltip = {
        "html": """
            <div style="font-family: Arial; padding: 8px; color: black;">
                <b>{label}</b><br/>
                {date_range}
            </div>
        """,
        "style": {"backgroundColor": "white", "color": "black", "fontSize": "14px", "padding": "10px"},
    }

    deck = pdk.Deck(layers=[layer], initial_view_state=view_state, map_style=None, tooltip=tooltip)

    event = st.pydeck_chart(
        deck, on_select="rerun", selection_mode="single-object", key="hotspot-map"
    )
    return clusters, event


def get_selected_cluster(clusters_df, event):
    if event is None:
        return None
    selection = getattr(event, "selection", None)
    if not selection:
        return None
    objects = selection.get("objects", {})
    selected = objects.get("hotspots", [])
    if not selected:
        return None
    cluster_id = selected[0].get("cluster_id")
    if cluster_id is None:
        return None
    rows = clusters_df[clusters_df["cluster_id"] == cluster_id]
    return rows.iloc[0] if not rows.empty else None

