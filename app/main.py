"""BirdyMap Streamlit application entry point."""

import sys
from pathlib import Path

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import os
from datetime import datetime, timedelta

import galah
import pandas as pd
import pydeck as pdk
import requests
import streamlit as st
from dotenv import load_dotenv
from streamlit_option_menu import option_menu

from app.services.ala import (
    load_sightings, search_species, species_des, species_info)
from app.services.analytics import build_daily_dataset, render_correlation_results
from app.services.maps import (
    get_selected_cluster, load_selected_sighting_weather, render_hotspot_map,
    render_sightings_map,
)
from app.services.weather import get_daily_weather

# Load optional local environment variables, then configure the ALA client.
load_dotenv()

try:
    galah_email = st.secrets["GALAH_EMAIL"]
except Exception:
    galah_email = os.getenv("GALAH_EMAIL", "")

# Use a writable location for Galah's configuration.
GALAH_CONFIG_FILE = "/tmp/galah_config.ini"

# Create the file if it does not already exist.
if not os.path.exists(GALAH_CONFIG_FILE):
    with open(GALAH_CONFIG_FILE, "w", encoding="utf-8") as config_file:
        config_file.write("")
st.write("Debug: ALA email loaded:", bool(galah_email))
st.write("Debug: ALA email length:", len(galah_email.strip()))
galah.galah_config(
    email=galah_email,
    data_profile="CSDM",
    config_file=GALAH_CONFIG_FILE,
)

# IMPORTANT: Make sure you have installed the following modules!
# pandas for data processing
# numpy for numerical data manipulation
# streamlit for web app frontend development
# streamlit_option_menu for navbar designs
# datetime and timedelta for handling dates and times in python
# galah for APA sightings data
# altair for the Correlation tab charts (installed with streamlit)
# DBSCAN for grouping nearby sightings into hotspot clusters
# spearmanr for the Correlation tab (scipy is installed with scikit-learn)

# Run the website by using the following code: 
# python -m streamlit run BirdyMapMain.py
# Make sure that the terminal you are using is in the directory the file is in!

# Credits:
# Leo: Main page content
# Kenny: UI design
# Jay: ALA sightings data integration
# Chloe: Hover tooltip, integrating weather data.

# Linking account


# set the browser tab title and icon  ----- Leo
st.set_page_config(
    page_title="Birdwatching app",
    page_icon="🐦",
    layout="wide"
)

# Website styling ----- Leo
st.markdown(
    """
    <style>

    /* --Main page-- */

    /* White background for the entire app */
    .stApp {
        background-color: #ffffff;
    }

    /* Main page text colour */
    .stApp,
    .stApp p,
    .stApp span,
    .stApp label,
    .stApp h1,
    .stApp h2,
    .stApp h3,
    .stApp h4,
    .stApp h5,
    .stApp h6 {
        color: #111111;
    }


    /* Hide Streamlit default top bar */

    header[data-testid="stHeader"] {
        display: none;
    }

    /* Prevents the sidebar from being collapsed so the search bar
        can never disappear with no way to bring it back. */

        [data-testid="stSidebarCollapseButton"] {
            display: none !important;
        }
    
        section[data-testid="stSidebar"] {
            min-width: 300px !important;
            max-width: 300px !important;
            transform: none !important;
            visibility: visible !important;
        }


    /* --Main page layout-- */

    .block-container {
        padding-top: 0.8rem;
        padding-left: 2rem;
        padding-right: 2rem;
        max-width: 100%;
    }


    /* --Sidebar-- */

    /* Dark grey sidebar */
    section[data-testid="stSidebar"] {
        background-color: #4a4a4a !important;
        border-right: 4px solid #ff6b21;
    }

    /* White text inside sidebar */
    section[data-testid="stSidebar"] * {
        color: #ffffff !important;
    }

    /* White input boxes inside sidebar */
    section[data-testid="stSidebar"] input {
        background-color: #ffffff !important;
        color: #000000 !important;
        border-radius: 0px !important;
    }
    
    /* Black placeholder text in sidebar search box */
    section[data-testid="stSidebar"] input::placeholder {
        color: #000000 !important;
        opacity: 1 !important;
    }


    /* --Home page-- */
    .st-key-hero-text-container {
        display: flex;
        padding-top: 185px;
        padding-right: 60px;
        padding-left: 60px;
    }

    .hero-text {
        display: flex;
        font-size: 80px;
        justify-content: center;
        color: #000000;
    }

    .hero-subtext {
        display: flex;
        padding-right: 60px;
        padding-left: 60px;
        justify-content: center;
        color: #000000;
    }

    /* BirdyMap logo and title */

    .birdymap-brand {
        display: flex;
        align-items: center;
        height: 70px;
        white-space: nowrap;
    }

    .birdymap-logo {
        font-size: 52px;
        margin-right: 16px;
        line-height: 1;
    }

    .birdymap-title {
        font-size: 42px;
        font-weight: 750;
        color: #111111;
        line-height: 1;
        margin: 0;
        padding: 0;
    }


    /* Navigation */

    .st-key-header-right iframe {
        display: block !important;
        border: none !important;
        background-color: #ffffff !important;
        color-scheme: light !important;
    }

    /* Make the navigation stay on one horizontal line */

    div[role="radiogroup"] {
        display: flex;
        flex-direction: row;
        justify-content: flex-end;
        align-items: center;
        width: 100%;
        gap: 42px;
        height: 70px;
        margin: 0;
        padding: 0;
    }

    /* Navigation text */
    div[role="radiogroup"] label {
        font-size: 18px !important;
        font-weight: 400 !important;
        color: #111111 !important;
        white-space: nowrap;
        cursor: pointer;
        margin: 0 !important;
        padding: 0 !important;
    }

    /* Hover effect */
    div[role="radiogroup"] label:hover {
        text-decoration: underline;
    }


    /* Orange line underneath top navigation bar */

    .header-orange-line {
        width: 100%;
        height: 4px;
        background-color: #ff6b21;
        margin-top: 4px;
        margin-bottom: 20px;
    }



    .st-key-sightings-filter {
        padding: 1rem;
        background-color: #4a4a4a;
        color: #ffffff;
        border: 4px solid #ff6b21;
    }

    /* Full slider track background */
    .st-key-time-slider div[data-baseweb="slider"] > div > div:nth-child(1) {
        background: #ffffff !important;
    }

    /* The highlighted/filled portion between the two handles */
    .st-key-time-slider div[data-baseweb="slider"] > div > div:nth-child(2) {
        background: #ff6b21 !important;
    }

    /* The draggable thumb(s) */
    .st-key-time-slider div[role="slider"] {
        background-color: #ff6b21 !important;
        border-color: #ff6b21 !important;
        box-shadow: none !important;
    }

    .st-key-time-slider label,
    .st-key-time-slider .stMarkdown,
    .st-key-time-slider p {
        color: #111111 !important;
    }

    .st-key-time-slider format,
    .st-key-time-slider .stMarkdown,
    .st-key-time-slider p {
        color: #ffffff !important;
    }

    .st-key-temperature-filter label,
    .st-key-temperature-filter .stMarkdown,
    .st-key-temperature-filter p {
        color: #ffffff !important;
    }

    .st-key-temperature-filter div[class*="placeholder"] {
        color: #999999 !important;
    }

    .st-key-rainfall-filter label,
    .st-key-rainfall-filter .stMarkdown,
    .st-key-rainfall-filter p {
        color: #ffffff !important;
    }

    .st-key-rainfall-filter div[class*="placeholder"] {
        color: #999999 !important;
    }

    /* Page headings */

    h1, h2, h3 {
        color: #111111 !important;
    }

    /* Streamlit widgets */

    /* Input widget background color and placeholder text color */
    div[data-baseweb="input"] > div  {
        background-color: #ffffff !important;
        color: #000000 !important;
    }


    /* Select widget background color and placeholder text color */

    div[data-baseweb="select"] > div {
        background-color: #ffffff !important;
        color: #000000 !important
    }


    /* Dropdown menu option background color and text color */

    li[role="option"] {
        background-color: #ffffff !important;
        color: #000000 !important;
    }


    /* Responsive adjustment */

    @media (max-width: 1000px) {

        .birdymap-title {
            font-size: 34px;
        }

        .birdymap-logo {
            font-size: 42px;
        }

        div[role="radiogroup"] {
            gap: 20px;
        }

        div[role="radiogroup"] label {
            font-size: 15px !important;
        }
    }

    </style>
    """,
    unsafe_allow_html=True
)

# left = logo + BirdyMap
# middle = flexible empty space
# right = navigation
header_left, header_space, header_right = st.columns([1, 2, 5])

with header_left:
    st.image("assets/images/birdymap_bird_logo.png")

with header_space:
    st.image("assets/images/birdymap_title.png")

with header_right:
    nav_box = st.container(key="header-right")
    with nav_box:
        page = option_menu(
            menu_title=None,
            options=["Home", "Visualisation", "Correlation", "About Us"],
            icons=None,
            orientation="horizontal",
            styles={
                "container": {"padding": "0", "background-color": "#ffffff"},
                "icon": {"color": "#111111", "font-size": "16px"},
                "nav": {"background-color": "#ffffff"},
                "nav-link": {
                    "font-size": "18px",
                    "color": "#111111",
                    "text-align": "center",
                    "margin": "0 10px"
                },
                "nav-link-selected": {
                    "background-color": "#ff6b21", 
                    "color": "white"
                },
            },
        )

# Orange line under the whole header
st.markdown(
    '<div class="header-orange-line"></div>',
    unsafe_allow_html=True
)

# Cache the species IDs recorded in Victoria for the dropdown

# Search bird species from the ALA dataset

# Load the sightings of the bird species

# Get the information and description of the selected bird species




# Sightings map tooltip: species, date, time, temperature, rainfall
# Using Open-Meteo's historical weather API 
# Chloe





        

                          



# Hotspot clustering (DBSCAN), similar to eBird's hotspot map -- groups
# nearby sightings into clusters sized/coloured by how many sightings
# fall in each one, instead of showing every point separately.













# Correlation tab helpers
# The aim is a real correlation, not just a description of the weather on
# sighting days. That needs a baseline: weather on EVERY day in a window,
# including days the bird was not recorded, so we can ask "is it recorded more
# often in some weather than you'd expect by chance?"


































### Home page content ----- Leo
if page == "Home":
    # Home page content
    hero_text_container = st.container(key="hero-text-container")

    with hero_text_container:
        st.markdown(
            '''
            <div class="hero-text">
            Welcome to BirdyMap
            </div>
            ''', 
            unsafe_allow_html=True
            )

        st.markdown(
            '''
            <div class="hero-subtext">
            BirdyMap is an interactive web application designed to help users explore bird sightings across different locations and time periods.
            </div>
            ''',
            unsafe_allow_html = True
        )

        st.markdown(
            '''
            <div class="hero-subtext">
            Use the navigation menu above to explore bird distribution,
            visualisations, environmental correlations, and information
            about the BirdyMap project.
            </div>
            ''',
            unsafe_allow_html = True
        )

        
elif page == "Correlation":
    # Correlation page content: weather on the days a species was recorded
    st.header("Correlation")

    st.write(
        """
        Is this bird recorded more often in certain weather? This compares every
        day in a period, including the days it wasn't seen, against that day's
        temperature and rainfall.
        """
    )

    corr_text = st.text_input(
        "Search species", placeholder="e.g. robin or magpie", key="corr-search",
        help="Enter a common or scientific name and press Enter to see matching birds.",
    )

    # Same reset as the Visualisation search: clear the old selection when the search text changes
    corr_text = " ".join(corr_text.split()).casefold()
    if st.session_state.get("corr-previous-search") != corr_text:
        st.session_state.pop("corr-species-select", None)
        st.session_state["corr-previous-search"] = corr_text

    corr_species = None
    if len(corr_text) >= 2:
        try:
            with st.spinner("Searching bird species..."):
                corr_matches = search_species(corr_text)
        except Exception as exc:
            corr_matches = None
            st.error( f"Bird search failed: {type(exc).__name__}: {exc}")
            st.exception(exc)

        if corr_matches is not None:
            if corr_matches.empty:
                st.warning("No matching bird species found. Try another name.")
            else:
                corr_by_id = corr_matches.set_index("taxonConceptID")
                corr_choice = st.selectbox(
                    "Select a species",
                    options=corr_by_id.index.tolist(),
                    format_func=lambda guid: (
                        f'{corr_by_id.loc[guid, "vernacular_name"]} '
                        f'({corr_by_id.loc[guid, "scientificName"]})'
                    ),
                    index=None,
                    placeholder="Choose a bird species",
                    key="corr-species-select",
                )
                if corr_choice is not None:
                    corr_species = corr_by_id.loc[corr_choice, "scientificName"]
    else:
        st.info("Enter at least two characters to search for a bird species.")

    if corr_species:
        this_year = datetime.now().year
        start_year = st.slider(
            "Analyse sightings from year", min_value=2015, max_value=this_year - 1,
            value=max(2015, this_year - 4), key="corr-start-year",
            help="More years means more days to compare. The app only loads sightings from 2015 onward.",
        )
        corr_sightings = load_sightings(corr_species)
        if corr_sightings.empty:
            st.warning("No sightings found for this species.")
        else:
            with st.spinner("Fetching daily weather..."):
                daily = build_daily_dataset(corr_sightings, start_year, get_daily_weather)
            if daily.empty:
                st.info("Weather data could not be retrieved for this period.")
            else:
                render_correlation_results(daily)
elif page == "About Us":
    # About us content
    st.header("About Us")

    st.write(
        """
        BirdyMap is developed as part of the FIT3164 project.
        """
    )

    st.write(
        """
        The project aims to provide an accessible and interactive platform
        for exploring Australian bird occurrence data.
        """
    )

### Visualisation Sidebar  -------------- Leo
elif page == "Visualisation":
    search_text = st.sidebar.text_input(
        "Search species", placeholder="e.g. robin or magpie",
        help="Enter a common or scientific name and press Enter to see matching birds.",
    )

    # Processes and cleans the input text such that the web app is able to match the input with the database species
    search_text = " ".join(search_text.split()).casefold()
    if st.session_state.get("previous-species-search") != search_text:
        st.session_state.pop("species-select", None)
        st.session_state.pop("selected_sighting_id", None)
        st.session_state.pop("selected_weather", None)
        st.session_state["previous-species-search"] = search_text

    
    search_query = None

    if len(search_text) >= 2:
        try:
            with st.spinner("Searching bird species..."):
                matches = search_species(search_text)

        except Exception as exc:
            matches = None
            st.sidebar.error(
                f"Bird search failed: {type(exc).__name__}: {exc}"
            )
            st.exception(exc)

        # Only process results if the search succeeded
        if matches is not None:
            if matches.attrs.get("truncated", False):
                st.sidebar.info(
                    "This search is broad. Enter a more specific name "
                    "for more complete results."
                )

            if matches.empty:
                st.sidebar.warning(
                    "No matching bird species found. Try another name."
                )
            else:
                by_id = matches.set_index("taxonConceptID")
                st.sidebar.caption(
                    f"{len(matches)} matching bird species"
                )

                chosen = st.sidebar.selectbox(
                    "Select a species",
                    options=by_id.index.tolist(),
                    format_func=lambda guid: (
                        f'{by_id.loc[guid, "vernacular_name"]} '
                        f'({by_id.loc[guid, "scientificName"]})'
                    ),
                    index=None,
                    placeholder="Choose a bird species",
                    key="species-select",
                )

                if chosen is not None:
                    selected = by_id.loc[chosen]
                    search_query = selected["scientificName"]

        if search_query:
            # If a bird species is chosen, then display the scientific names, vernacular (common) names, and the description of the bird sourced from a wikipedia article if such page for the selected species exists.
            bird_info = {
                "scientific_name": search_query,
                "vernacular_name": selected["vernacular_name"],
                "guid": chosen,
                "rank": selected["rank"],
            }
            description = species_des(search_query, search_query, chosen) or {}

            if description.get("image_url"):
                # If an image is found in said article, update the web app's image to that image found in the wiki page.
                st.sidebar.image(description["image_url"])
            else:
                # Else, use the default placeholder bird image instead
                st.sidebar.image("assets/images/default_placeholder_bird_image.png")

            # Update vernacular (common) name and scientific name to the selected bird species.
            st.sidebar.subheader(bird_info["vernacular_name"])
            st.sidebar.caption(bird_info["scientific_name"])

            if bird_info.get("rank") and bird_info["rank"] != "species":
                st.sidebar.caption(f"matched at {bird_info['rank']}, not a single species")

            # Description update
            if description.get("description"):
                st.sidebar.write(description["description"])
            else:
                st.sidebar.caption("No description")

            # link to ala page
            if bird_info.get("guid"):
                st.sidebar.markdown(
                    f'''<a href="https://bie.ala.org.au/species/{bird_info["guid"]}" target="_blank"
                    style="display:block;text-align:center;padding:0.5rem 1rem;margin-bottom:0.6rem;
                    background:#6e6e6e;color:#ffffff;border:1px solid #8a8a8a;border-radius:0;
                    text-decoration:none;">More information</a>''',
                    unsafe_allow_html=True,
                )

            # link to Open-Meteo weather data
            selected_weather = st.session_state.get("selected_weather")
            weather_url = (
                selected_weather["source_url"]
                if selected_weather
                else "https://open-meteo.com/en/docs/historical-weather-api"
            )
            st.sidebar.markdown(
                f'''<a href="{weather_url}" target="_blank"
                style="display:block;text-align:center;padding:0.5rem 1rem;
                background:#6e6e6e;color:#ffffff;border:1px solid #8a8a8a;border-radius:0;
                text-decoration:none;">Weather data (Open-Meteo)</a>''',
                unsafe_allow_html=True,
            )

    else:
        # When there are no inputs, show a text to prompt the user to enter input of choice and the default placeholder bird image.
        st.sidebar.text("Enter at least two characters to search for birds")
        st.sidebar.image("assets/images/default_placeholder_bird_image.png")

    # Apply filters (IN PROGRESS)
    if search_query:
        filtered = load_sightings(search_query)
        if filtered.empty:
            st.warning(f"No sightings found")
    else:
        filtered = pd.DataFrame(columns=["species", "lat", "lon", "date"])
        st.info("Enter a species name in the sidebar to see sightings on the map.")


    ## Container for the filter widgets
    filter_container = st.container(key="sightings-filter")

    with filter_container:
        # Splits each month from January 2015 to December 2026 (Takes into account for days-in-a-month inconsistency for each month)
        month_options = pd.date_range(
            start="2015-01-01", end="2026-12-01", freq="MS"
        ).to_pydatetime().tolist()

        # Creates slider using the month_options
        date_range = st.select_slider(
            "Select date range",
            options=month_options,
            value=(month_options[0], month_options[-1]),
            format_func=lambda d: d.strftime("%m/%Y"),
            key="time-slider"
        )
   
    # If there are sightings found, we apply the date filter.
    if len(filtered):
        start_date, end_date = date_range
        filtered = filtered[
            (filtered["date"] >= pd.to_datetime(start_date, utc=True)) &
            (filtered["date"] <= pd.to_datetime(end_date,utc=True))
        ]
        filtered = filtered.head(500)


    # If there are sightings found, show details on click
    if len(filtered):
            st.write(f"Showing {len(filtered)} sightings")

            map_mode = st.radio(
                "Map view",
                ["Individual sightings", "Hotspot clusters","Density map"],
                horizontal=True,
                key="map-view-mode",
            )

            if map_mode == "Hotspot clusters":
                cluster_radius_km = st.slider(
                    "Group sightings within", min_value=1, max_value=25, value=5,
                    format="%d km", key="hotspot-radius",
                    help="Sightings closer together than this are merged into one hotspot, like eBird's hotspot map.",
                )

                clusters_df, cluster_event = render_hotspot_map(filtered, radius_km=cluster_radius_km, min_samples=1)

                selected_cluster = get_selected_cluster(clusters_df, cluster_event)
                if selected_cluster is not None:
                    st.subheader(f"{selected_cluster['label']} in this hotspot")
                    st.caption(f"Recorded {selected_cluster['date_range']}")

            elif map_mode == "Density map":
                heat_layer = pdk.Layer("HeatmapLayer",data=filtered,get_position=["lon", "lat"],
                    get_weight=1,radius_pixels=50,intensity=1,threshold=0.05,)

                map_focus = pdk.ViewState(latitude=filtered["lat"].mean(), longitude=filtered["lon"].mean(), zoom=6,)

                deck = pdk.Deck(layers=[heat_layer], initial_view_state=map_focus, map_style=None)

                st.pydeck_chart(deck)

            else:
                # render map
                map_df, map_event = render_sightings_map(filtered)

                # if user clicked a sighting, fetch its weather
                load_selected_sighting_weather(map_df, map_event)

            
            

    else:
        st.info("No sightings match your filters.")