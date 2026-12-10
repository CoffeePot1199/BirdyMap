# BirdyMap 🐦

BirdyMap is an interactive birdwatching and occurrence-exploration application built with Streamlit. It lets users search for Australian bird species, explore occurrence records on interactive maps, identify sighting hotspots, and examine relationships between sightings and weather conditions.

## Live Demo

🚀 **Try BirdyMap here:**
https://birdymap.streamlit.app/

Explore Australian bird sightings, interactive maps,
hotspots and weather correlations.

## Features

- Search bird taxa using the Atlas of Living Australia (ALA)
- Explore occurrence records on an interactive map
- View sightings as individual points, hotspot clusters, or a density map
- Inspect weather context for selected sightings using Open-Meteo
- Explore summary relationships between weather conditions and sighting frequency

## Technology

Python · Streamlit · pandas · NumPy · galah · PyDeck · scikit-learn · SciPy · Altair

## Quick start

Python 3.10 or newer is recommended.

```bash
git clone https://github.com/CoffeePot1199/BirdyMap.git
cd BirdyMap
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
 .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

Copy `.env.example` to `.env` and replace the placeholder with your ALA email. The app loads this file locally. For deployment, add `GALAH_EMAIL` to your hosting platform’s secrets. Never commit your real `.env` file.

Run the app from the repository root:

```bash
streamlit run app/main.py
```

## Repository layout

```text
BirdyMap/
├── app/
│   ├── main.py                 # Streamlit interface and page flow
│   └── services/               # ALA, weather, maps and analytics logic
├── assets/images/              # Brand and placeholder images
├── data/                       # Data provenance and future data workflows
├── docs/                       # Screenshots and project documentation
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Data sources

- Bird occurrence and taxonomic information: [Atlas of Living Australia](https://www.ala.org.au/) via the `galah` package and ALA services.
- Weather information: [Open-Meteo](https://open-meteo.com/).
- Species descriptions/images may be retrieved from Wikipedia where available.

Check each provider's terms, attribution requirements and data licence before redistributing downloaded records.

## Notes and limitations

- The application makes live requests to external data providers, so availability and response times depend on those services.

## ScreenShots
## Screenshots

### Visualisation

![BirdyMap Search](docs/screenshots/search.png)

![BirdyMap Hotspot Map](docs/screenshots/hotspot.png)

![BirdyMap Density Map](docs/screenshots/densitymap.png)

### Correlation

![BirdyMap Correlation Bar Chart](docs/screenshots/collerationbar.png)

![BirdyMap Correlation Dot Plot](docs/screenshots/dotplot.png)

## Contributors

BirdyMap was developed as a collaborative university project by a team of four members.

| Team Member | Responsibility |
|---|---|
| Kenny Lukito | Frontend Development |
| Leyuan (Leo) Zong | Frontend Development |
| Chloe Tang | Backend Development |
| Jay Pareek | Backend Development |

All team members contributed to the collaborative development of BirdyMap, combining frontend and backend development to create an interactive birdwatching and biodiversity exploration platform.
