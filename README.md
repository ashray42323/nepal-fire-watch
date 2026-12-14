# Nepal Fire Watch
**Where and when Nepal's forests burn: 14 years of NASA satellite data (2012–2025)**

An interactive dashboard and analysis of **682,887 NASA fire detections** over Nepal. It answers four questions for forest and disaster officials: **when** fires happen, **whether** it is getting worse, **where** they concentrate, and **why** some years are much worse.

## Key findings
| | Finding |
|---|---|
| When | 89% of fire detections happen in March–May, and 55% in April alone |
| Trend | Bad years, not a steady rise: the worst year (2016) had 7.6x the fires of the calmest (2015) |
| Where | 12 of 77 districts hold half of all fires. Dang was in the national top 10 in all 14 years |
| Why | Districts rise and fall together (median r = 0.79), so the bad years are driven by weather (dry winters), not local events |

## What's inside
```
app.py                         Streamlit dashboard (6 tabs)
notebooks/01_fire_analysis.ipynb   Data checks, cleaning, spatial join, analysis, limits (executed)
notebooks/build_notebook.py        Script that builds the notebook
data/raw/                      Original NASA FIRMS export (zip, 682,887 rows)
data/processed/                Cleaned data used by the app (parquet)
data/geo/                      District and province boundaries (GeoJSON)
static/world_110m.json         Plotly base map, served locally so maps work offline
```

## Run it on your laptop
```bash
pip install -r requirements.txt
streamlit run app.py
```
The app opens at https://nepal-fire-watch.streamlit.app/. To re-run the analysis: `pip install -r requirements-notebook.txt`, then open the notebook.

## Put it online (free)
1. Create a GitHub repository and upload this whole folder (keep the folder structure).
2. Go to share.streamlit.io, sign in with GitHub, and click **Create app**.
3. Choose the repository, branch `main`, main file `app.py`, then click **Deploy**.
You get a public link you can share with the class.

## Data
* NASA FIRMS, VIIRS 375 m active fire product (Suomi NPP and NOAA-20), Collection 2, Nepal, 20 Jan 2012 – 31 Dec 2025.
* District boundaries: Survey Department of Nepal / OCHA, via github.com/mesaugat/geoJSON-Nepal.

## Method in brief
1. Quality checks: no missing values or duplicates. Removed 92 non-vegetation hot spots and flagged 70,384 low-confidence points.
2. Time converted from UTC to Nepal time (UTC+5:45).
3. Spatial join of every point to one of 77 districts.
4. About half of Suomi NPP detections since 2019 are also seen by NOAA-20, so year-to-year comparisons use **Suomi NPP only**.

## Limitations
Detections are not the same as fires or burned area. Clouds and tree cover hide some fires. Satellites pass only twice a day. The data does not show causes. Large districts collect more fires (use the per-100 km² view).
