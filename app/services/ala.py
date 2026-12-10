
from __future__ import annotations

import json

import galah
import pandas as pd
import requests
import streamlit as st


# --------------------------------------------------
# BIRD SPECIES SEARCH
# --------------------------------------------------

@st.cache_data(ttl=3600, show_spinner=False)
def search_species(name: str) -> pd.DataFrame:
    """
    Search the Atlas of Living Australia's species index.

    Returns accepted bird species only.
    The search no longer depends on a separate Victorian
    species-list request, which was causing the search to fail.
    """

    name = " ".join(name.split())

    columns = [
        "scientificName",
        "vernacular_name",
        "taxonConceptID",
        "rank",
    ]

    if len(name) < 2:
        return pd.DataFrame(columns=columns)

    rows = []
    truncated = False

    for start in range(0, 500, 100):

        response = requests.get(
            "https://bie.ala.org.au/ws/search.json",
            params={
                "q": json.dumps(name),
                "fq": "rank:species",
                "pageSize": 100,
                "start": start,
            },
            timeout=15,
        )

        response.raise_for_status()

        payload = response.json()

        if "error" in payload or "searchResults" not in payload:
            raise ValueError(
                "ALA returned an invalid species search response"
            )

        result = payload["searchResults"]
        hits = result.get("results", [])

        for hit in hits:

            if (
                str(hit.get("class", "")).casefold() != "aves"
                or str(hit.get("rank", "")).casefold() != "species"
                or str(hit.get("taxonomicStatus", "")).casefold()
                != "accepted"
            ):
                continue

            scientific_name = hit.get("scientificName")
            guid = hit.get("guid")

            if scientific_name and guid:

                rows.append({
                    "scientificName": scientific_name,
                    "vernacular_name": (
                        hit.get("commonNameSingle")
                        or hit.get("commonName")
                        or scientific_name
                    ),
                    "taxonConceptID": guid,
                    "rank": "species",
                })

        total = int(result.get("totalRecords", 0))

        truncated = total > start + len(hits)

        if not hits or not truncated:
            break

    matches = pd.DataFrame(rows, columns=columns)

    matches = matches.drop_duplicates(
        subset="taxonConceptID"
    )

    if not matches.empty:
        matches = matches.sort_values(
            ["vernacular_name", "scientificName"],
            key=lambda col: col.str.casefold(),
        ).reset_index(drop=True)

    matches.attrs["truncated"] = truncated

    return matches


# --------------------------------------------------
# LOAD BIRD SIGHTINGS
# --------------------------------------------------

@st.cache_data(ttl=3600, show_spinner="Fetching")
def load_sightings(
    name: str,
    max_records: int = 500,
) -> pd.DataFrame:
    """
    Retrieve bird occurrence records from ALA.

    Sightings are restricted to Victoria from 2015 onward.
    """

    empty = pd.DataFrame(
        columns=["species", "lat", "lon", "date"]
    )

    if not name:
        return empty

    try:

        rec = galah.atlas_occurrences(
            taxa=name,
            filters=[
                "year>=2015",
                "stateProvince=Victoria",
            ],
            fields=[
                "scientificName",
                "decimalLatitude",
                "decimalLongitude",
                "eventDate",
            ],
            config_file="/tmp/galah_config.ini",
        )

    except Exception as exc:

        st.error(f"Error fetching bird sightings: {exc}")

        return empty

    if rec is None or rec.empty:
        return empty

    rec = rec.dropna(
        subset=[
            "decimalLatitude",
            "decimalLongitude",
            "eventDate",
        ]
    )

    rec = rec.drop_duplicates(
        subset=[
            "decimalLatitude",
            "decimalLongitude",
            "eventDate",
        ]
    )

    rec = rec.rename(
        columns={
            "scientificName": "species",
            "decimalLatitude": "lat",
            "decimalLongitude": "lon",
            "eventDate": "date",
        }
    )

    rec["date"] = pd.to_datetime(
        rec["date"],
        format="mixed",
        utc=True,
    )

    rec = rec.sort_values(
        "date",
        ascending=False,
    )

    return rec.head(max_records).reset_index(drop=True)


# --------------------------------------------------
# SPECIES INFORMATION
# --------------------------------------------------

@st.cache_data(ttl=3600, show_spinner=False)
def species_info(name: str):
    """
    Retrieve taxonomic information for a bird species.
    """

    if not name:
        return None

    try:
        bird = galah.search_taxa(name)

    except Exception:
        return None

    if bird is None or bird.empty:
        return None

    row = bird.iloc[0]

    return {
        "scientific_name": row.get("scientificName", name),
        "vernacular_name": row.get("vernacular_name", name),
        "guid": row.get("taxonConceptID"),
        "rank": row.get("rank"),
    }


# --------------------------------------------------
# CLEAN SCIENTIFIC NAMES
# --------------------------------------------------

def clean_scientific_name(name: str) -> str:
    """
    Remove bracketed subgenus names for Wikipedia searches.

    Example:
    Petroica (Littlera) phoenicea
    becomes:
    Petroica phoenicea
    """

    kept = []
    depth = 0

    for ch in name:

        if ch == "(":
            depth += 1

        elif ch == ")":
            depth = max(depth - 1, 0)

        elif depth == 0:
            kept.append(ch)

    return " ".join(
        "".join(kept).split()
    )


# --------------------------------------------------
# WIKIPEDIA SPECIES INFORMATION
# --------------------------------------------------

@st.cache_data(ttl=3600, show_spinner=False)
def _wikipedia_summary(search_name: str) -> dict:
    """
    Retrieve a Wikipedia species summary and thumbnail.
    """

    url = (
        "https://en.wikipedia.org/api/rest_v1/page/summary/"
        f"{search_name.replace(' ', '_')}"
    )

    headers = {
        "User-Agent": (
            "BirdyMap/1.0 "
            "(FIT3164 student project; "
            "contact: your-email@example.com)"
        )
    }

    response = requests.get(
        url,
        headers=headers,
        timeout=5,
    )

    if response.status_code == 404:
        return {
            "description": None,
            "image_url": None,
        }

    response.raise_for_status()

    data = response.json()

    return {
        "description": data.get("extract"),
        "image_url": data.get("thumbnail", {}).get("source"),
    }


def species_des(
    name: str,
    s_name: str = None,
    guid: str = None,
):
    """
    Retrieve a bird description and image from Wikipedia.
    """

    search_name = clean_scientific_name(
        s_name or name or ""
    )

    if not search_name:
        return None

    try:
        return _wikipedia_summary(search_name)

    except Exception:

        return {
            "description": None,
            "image_url": None,
        }
