"""Nepal Fire Watch - interactive dashboard (DCS 402 final project).
Run:  streamlit run app.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

ROOT = Path(__file__).parent
st.set_page_config(page_title="Nepal Fire Watch", page_icon="assets/icon.png", layout="wide")

# ---------- look: plain report style ----------
INK, FIRE, GREY, LIGHT = "#1d1d1b", "#b2182b", "#bdbdbd", "#e6e6e6"
SCALE = [[0, "#ffffcc"], [.25, "#fed976"], [.5, "#fd8d3c"], [.75, "#e31a1c"], [1, "#800026"]]  # ColorBrewer YlOrRd
C5 = [[255, 255, 178], [254, 204, 92], [253, 141, 60], [240, 59, 32], [189, 0, 38]]  # YlOrRd, 5 classes
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

pio.templates["fw"] = go.layout.Template(layout=dict(
    font=dict(family="Libre Franklin, Arial, sans-serif", size=13, color=INK),
    paper_bgcolor="white", plot_bgcolor="white", margin=dict(l=8, r=8, t=48, b=8),
    title=dict(x=0, xanchor="left", font=dict(size=16)),
    xaxis=dict(showgrid=False, linecolor="#9a9a9a", ticks="outside", tickcolor="#9a9a9a"),
    yaxis=dict(showgrid=True, gridcolor="#efefef", zeroline=False),
    hoverlabel=dict(bgcolor="white", bordercolor="#9a9a9a", font=dict(family="Libre Franklin, Arial", color=INK)),
    showlegend=False))
pio.templates.default = "fw"
CFG = {"displayModeBar": False}
GCFG = {"displayModeBar": False, "topojsonURL": "app/static/", "scrollZoom": False}  # base map served locally, no CDN

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Libre+Franklin:wght@400;600;800&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, button, input, label {font-family:'Libre Franklin', Arial, sans-serif;}
h1, h2, h3 {font-family:'Libre Franklin', Arial, sans-serif !important; letter-spacing:-0.01em;}
h1 {font-weight:800 !important; font-size:2.6rem !important; line-height:1.05 !important;}
h2 {font-weight:800 !important; font-size:1.6rem !important;}
h3 {font-weight:600 !important; font-size:1.15rem !important;}
.block-container {padding-top:3.5rem; max-width:1300px;}
.kpi {padding:.2rem 0 .6rem 0;}
.kpi .l {font-size:.9rem; color:#555;}
.kpi .v {font-size:2.1rem; font-weight:800; line-height:1.1;}
.kpi .s {font-size:.85rem; color:#666;}
[data-testid="stMetricValue"] {font-weight:800; font-size:2rem;}
[data-testid="stMetricLabel"] p {font-size:.9rem; color:#555;}
.kicker {color:#b2182b; font-weight:600; margin-bottom:-.6rem;}
.lede {font-size:1.12rem; max-width:62rem; color:#333;}
.note {font-size:.85rem; color:#666;}
.box {border-left:3px solid #b2182b; background:#f8f7f4; padding:.8rem 1rem; margin:.4rem 0 1rem 0;}
.stTabs [data-baseweb="tab"] {font-weight:600; font-size:1rem;}
</style>""", unsafe_allow_html=True)


# ---------- data ----------
@st.cache_resource
def load():
    df = pd.read_parquet(ROOT / "data/processed/fires_clean.parquet")
    for c in ["district", "province", "daynight", "satellite", "confidence"]:
        df[c] = df[c].astype(str)
    geo = json.loads((ROOT / "data/geo/districts.geojson").read_text())
    area = pd.Series({f["properties"]["district"]: f["properties"]["area_km2"] for f in geo["features"]})
    prov_of = pd.Series({f["properties"]["district"]: f["properties"]["province"] for f in geo["features"]})
    return df, geo, area, prov_of


df, GEO, AREA, PROV_OF = load()
ALL_PROV = sorted(df.province.unique())
PIPE = {"Raw NASA detections": 682_887, "Vegetation fires only": len(df),
        "Nominal/high confidence": int(df.conf_ok.sum()),
        "One satellite (fair over time)": int((df.conf_ok & df.snpp).sum())}

DISTRICTS = [f["properties"]["district"] for f in GEO["features"]]


def base_map(fig, height=470):
    """Nepal district outlines as a quiet base layer, then frame the map on Nepal."""
    fig.add_trace(go.Choropleth(geojson=GEO, featureidkey="properties.district", locations=DISTRICTS,
                                z=[0] * len(DISTRICTS), colorscale=[[0, "#f3f2ef"], [1, "#f3f2ef"]], showscale=False,
                                marker=dict(line=dict(width=.6, color="#c8c8c8")), hoverinfo="skip"))
    fig.update_geos(fitbounds=False, visible=False, projection_type="mercator", bgcolor="white",
                    lonaxis_range=[80.0, 88.3], lataxis_range=[26.3, 30.5])
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=40, b=0))
    return fig

# ---------- sidebar filters ----------
with st.sidebar:
    st.markdown("### Filters")
    yr = st.slider("Years", 2012, 2025, (2012, 2025))
    season = st.radio("Months", ["All year", "Fire season (Mar-May)", "Choose months"], index=0)
    if season == "All year":
        months = list(range(1, 13))
    elif season.startswith("Fire"):
        months = [3, 4, 5]
    else:
        months = [MONTHS.index(m) + 1 for m in st.multiselect("Months", MONTHS, MONTHS[2:5])] or list(range(1, 13))
    provs = st.multiselect("Provinces", ALL_PROV, placeholder="All provinces")
    sat = st.radio("Satellites", ["Suomi NPP only", "Both satellites"],
                   help="NOAA-20 starts in 2018 and sees many of the same fires. Use one satellite to compare years fairly.")
    low = st.checkbox("Include low-confidence detections", False)
    st.markdown("---")
    st.markdown('<p class="note">Data: NASA FIRMS, VIIRS 375 m active fires, 20 Jan 2012 to 31 Dec 2025. '
                'Boundaries: Survey Department of Nepal / OCHA (77 districts).</p>', unsafe_allow_html=True)

mask = df.year.between(*yr) & df.month.isin(months)
if provs:
    mask &= df.province.isin(provs)
if sat == "Suomi NPP only":
    mask &= df.snpp
if not low:
    mask &= df.conf_ok
F = df[mask]
NYEARS = yr[1] - yr[0] + 1

# ---------- header ----------
st.markdown('<p class="kicker">DCS 402 final project</p>', unsafe_allow_html=True)
st.title("Nepal burns every spring, in the same places")
st.markdown('<p class="lede">Fourteen years of NASA satellite data show that Nepal\'s forest fires are not random. '
            'They come in a short season, hit the same districts again and again, and grow much worse in dry years. '
            'That makes them predictable, and preventable.</p>', unsafe_allow_html=True)
summary = (f"Showing {yr[0]}–{yr[1]} · {season if season != 'Choose months' else ', '.join(MONTHS[m-1] for m in months)} · "
           f"{', '.join(provs) if provs else 'all provinces'} · {sat} · "
           f"{'all confidence levels' if low else 'nominal/high confidence'} · {len(F):,} detections")
st.caption(summary)
if sat == "Both satellites":
    st.warning("Both satellites selected. From 2018 the same fire is often counted twice, so later years look bigger. "
               "Good for maps, not for comparing years.")
if F.empty:
    st.error("No detections match these filters. Widen the years, months or provinces.")
    st.stop()


def fmt(n):
    return f"{n:,.0f}"


def kpi(col, label, value, sub=""):
    col.markdown(f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div>'
                 f'<div class="s">{sub}</div></div>', unsafe_allow_html=True)


def district_table(F):
    d = F.groupby("district", observed=True).size().rename("detections").reset_index()
    d = d[d.detections > 0]
    d["province"] = d.district.map(PROV_OF)
    d["per_100_km2"] = d.detections / d.district.map(AREA) * 100
    d["share"] = d.detections / len(F) * 100
    return d.sort_values("detections", ascending=False).reset_index(drop=True)


DT = district_table(F)
cum = DT.detections.cumsum() / DT.detections.sum()
N50 = int((cum < .5).sum() + 1)
by_year = F.groupby("year").size().reindex(range(yr[0], yr[1] + 1), fill_value=0)
by_month = F.groupby("month").size().reindex(range(1, 13), fill_value=0)

tabs = st.tabs(["The problem", "When it burns", "Where it burns", "Why, and what to do", "Fire map", "3D views", "Method and limits"])

# ======================================================================
# 1. THE PROBLEM
# ======================================================================
with tabs[0]:
    c = st.columns(5)
    kpi(c[0], "Fire detections", fmt(len(F)), f"{yr[0]}–{yr[1]}")
    kpi(c[1], "Days with fire", fmt(F.date.nunique()), f"out of {fmt((pd.Timestamp(yr[1],12,31)-pd.Timestamp(yr[0],1,1)).days+1)} days")
    kpi(c[2], "Worst year", f"{by_year.idxmax()}", f"{fmt(by_year.max())} detections")
    peak_m = by_month.idxmax()
    kpi(c[3], "Peak month", MONTHS[peak_m - 1], f"{by_month.max()/len(F):.0%} of all fires")
    kpi(c[4], "Districts holding half", f"{N50} of 77", "of all fire detections")

    daily = F.groupby("date").size()
    fig = go.Figure(go.Scatter(x=daily.index, y=daily.values, mode="lines", line=dict(color=FIRE, width=1),
                               fill="tozeroy", fillcolor="rgba(178,24,43,.25)",
                               hovertemplate="%{x|%d %b %Y}: %{y:,} detections<extra></extra>"))
    top = daily.nlargest(1)
    fig.add_annotation(x=top.index[0], y=top.iloc[0], text=f"Worst day: {top.index[0]:%d %b %Y} ({fmt(top.iloc[0])})",
                       showarrow=True, arrowhead=0, ax=60, ay=-10, font=dict(size=12))
    fig.update_layout(title="Every spike is one spring: fire detections per day", height=360,
                      xaxis=dict(rangeslider=dict(visible=True, thickness=.07)), yaxis_title="detections per day")
    st.plotly_chart(fig, width="stretch", config=CFG)

    a, b = st.columns([1.1, 1])
    with a:
        st.subheader("Why it matters")
        st.markdown("""
- **Health.** In spring 2021, smoke pushed Kathmandu's air to "hazardous". The government closed schools for four days.
- **Forests and people.** Fires destroy forest, wildlife habitat and community forest income, and they threaten homes in the hills.
- **Limited resources.** Forest offices and community forest groups have few people and little money. They need to know **when** and **where** to act.

**Our question:** *When and where does Nepal burn, is it getting worse, and where should prevention go first?*
""")
        st.markdown('<p class="note">Sources: Al Jazeera / Reuters (9 Apr 2021); The Kathmandu Post (27 Mar 2021).</p>',
                    unsafe_allow_html=True)
    with b:
        st.subheader("From 682,887 rows to one fair measure")
        pv = pd.Series(PIPE)
        fig = go.Figure(go.Bar(y=pv.index[::-1], x=pv.values[::-1], orientation="h",
                               marker_color=[FIRE, GREY, GREY, GREY], text=[fmt(v) for v in pv.values[::-1]],
                               textposition="outside", cliponaxis=False, hoverinfo="skip"))
        fig.update_layout(height=250, margin=dict(t=10, r=70), xaxis=dict(visible=False),
                          yaxis=dict(showgrid=False))
        st.plotly_chart(fig, width="stretch", config=CFG)
        st.markdown('<p class="note">We removed 92 factory and gas-flare hot spots and 70,384 low-confidence points. '
                    'From 2019, about half of Suomi NPP detections are also seen by NOAA-20 at the same spot on the same day, '
                    'so year-to-year charts use Suomi NPP only.</p>', unsafe_allow_html=True)

# ======================================================================
# 2. WHEN
# ======================================================================
with tabs[1]:
    ms = by_month / by_month.sum()
    spring = ms.loc[[3, 4, 5]].sum()
    if {3, 4, 5} <= set(months):
        st.header(f"{spring:.0%} of fires happen in just three months: March, April and May")
    else:
        st.header(f"In the months you selected, {MONTHS[int(ms.idxmax()) - 1]} has the most fires")
    a, b = st.columns([1.35, 1])
    with a:
        hm = F.groupby(["year", "month"]).size().unstack(fill_value=0).reindex(
            index=range(yr[0], yr[1] + 1), columns=range(1, 13), fill_value=0)
        fig = go.Figure(go.Heatmap(z=hm.values, x=MONTHS, y=[str(y) for y in hm.index], colorscale=SCALE,
                                   xgap=1, ygap=1, colorbar=dict(title="detections", thickness=10),
                                   hovertemplate="%{x} %{y}: %{z:,} detections<extra></extra>"))
        fig.update_layout(title="The same bright band every year", height=430, margin=dict(t=80),
                          yaxis=dict(autorange="reversed", showgrid=False, type="category"), xaxis=dict(side="top", ticks="", type="category"))
        st.plotly_chart(fig, width="stretch", config=CFG)
    with b:
        fig = go.Figure(go.Bar(x=MONTHS, y=ms.values * 100,
                               marker_color=[FIRE if m in (3, 4, 5) else GREY for m in range(1, 13)],
                               text=[f"{v*100:.0f}%" if v >= .01 else "" for v in ms.values], textposition="outside",
                               cliponaxis=False, hovertemplate="%{x}: %{y:.1f}% of fires<extra></extra>"))
        fig.update_layout(title=f"{MONTHS[int(ms.idxmax()) - 1]} alone: {ms.max():.0%}", height=430, yaxis=dict(visible=False))
        st.plotly_chart(fig, width="stretch", config=CFG)

    st.header("Some years are far worse than others")
    st.markdown("Click a bar to see that year's fire season day by day.")
    if "year_sel" not in st.session_state or not (yr[0] <= st.session_state.year_sel <= yr[1]):
        st.session_state.year_sel = int(by_year.idxmax())
    ysel = st.session_state.year_sel
    fig = go.Figure(go.Bar(x=by_year.index, y=by_year.values,
                           marker_color=[FIRE if y == ysel else GREY for y in by_year.index],
                           hovertemplate="%{x}: %{y:,} detections<extra></extra>"))
    mx, mn = by_year.idxmax(), by_year[by_year > 0].idxmin()
    for y_, t in [(mx, "worst"), (mn, "calmest")]:
        fig.add_annotation(x=y_, y=by_year[y_], text=f"{t}: {fmt(by_year[y_])}", showarrow=False, yshift=12, font=dict(size=12))
    ratio = by_year.max() / max(by_year[by_year > 0].min(), 1)
    fig.update_layout(title=f"The worst year had {ratio:.1f}x the fires of the calmest", height=330,
                      xaxis=dict(dtick=1), yaxis_title="detections", clickmode="event+select")
    ev = st.plotly_chart(fig, width="stretch", config=CFG, on_select="rerun", selection_mode="points", key="yearbars")
    pts = ev.selection.points if ev and ev.selection else []
    if pts:
        clicked = int(pts[0]["x"])
        if clicked != st.session_state.get("_last_year_click"):
            st.session_state._last_year_click = clicked
            st.session_state.year_sel = clicked
            st.rerun()
    if sat == "Both satellites":
        st.caption("Note: both satellites are counted, so years from 2018 on are inflated.")

    # selected-year daily curve against the average
    Y = F[F.year == ysel]
    base = pd.Timestamp("2023-01-01")
    doy_y = Y.groupby("doy").size().reindex(range(1, 367), fill_value=0).rolling(7, center=True, min_periods=1).mean()
    doy_all = (F.groupby("doy").size().reindex(range(1, 367), fill_value=0) / NYEARS).rolling(7, center=True, min_periods=1).mean()
    xd = [base + pd.Timedelta(days=d - 1) for d in range(1, 367)]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xd, y=doy_all.values, mode="lines", line=dict(color=GREY, width=2),
                             name="average year", hovertemplate="%{x|%d %b}: %{y:,.0f} per day (average)<extra></extra>"))
    fig.add_trace(go.Scatter(x=xd, y=doy_y.values, mode="lines", line=dict(color=FIRE, width=2.5),
                             name=str(ysel), hovertemplate="%{x|%d %b}: %{y:,.0f} per day<extra></extra>"))
    fig.add_annotation(x=xd[int(doy_all.idxmax()) - 1], y=doy_all.max(), text="average year", showarrow=False,
                       yshift=10, font=dict(color="#777"))
    pk = int(doy_y.idxmax())
    fig.add_annotation(x=xd[pk - 1], y=doy_y.max(), text=f"{ysel}", showarrow=False, yshift=10, font=dict(color=FIRE))
    fig.update_layout(title=f"{ysel} compared with the average year (7-day average)", height=330,
                      xaxis=dict(range=[base, base + pd.Timedelta(days=180)], tickformat="%b"),
                      yaxis=dict(title="detections per day", rangemode="tozero"))
    st.plotly_chart(fig, width="stretch", config=CFG)
    if len(Y):
        half = Y.doy.median()
        peak_day = Y.groupby("date").size()
        st.markdown(f'<div class="box">In <b>{ysel}</b> there were <b>{fmt(len(Y))}</b> detections, '
                    f'{len(Y)/max(by_year.mean(),1):.1f}x the average year in this view. Half of them had happened by '
                    f'<b>{(base + pd.Timedelta(days=half-1)):%d %B}</b>, and the worst day was '
                    f'<b>{peak_day.idxmax():%d %B}</b> with {fmt(peak_day.max())} detections.</div>', unsafe_allow_html=True)

# ======================================================================
# 3. WHERE
# ======================================================================
with tabs[2]:
    st.header(f"Half of all fires happen in just {N50} of Nepal's 77 districts")
    metric = st.segmented_control("Colour the map by", ["Total detections", "Per 100 km² (fair for size)"],
                                  default="Total detections")
    col = "per_100_km2" if metric and metric.startswith("Per") else "detections"
    if "district" not in st.session_state or st.session_state.district not in set(DT.district):
        st.session_state.district = DT.district.iloc[0]

    a, b = st.columns([1.7, 1])
    with a:
        allD = pd.DataFrame({"district": AREA.index}).merge(DT, on="district", how="left").fillna(
            {"detections": 0, "per_100_km2": 0, "share": 0})
        allD["province"] = allD.district.map(PROV_OF)
        fig = go.Figure(go.Choropleth(
            geojson=GEO, featureidkey="properties.district", locations=allD.district, z=allD[col],
            colorscale=SCALE, zmin=0, marker=dict(line=dict(width=.6, color="white")),
            colorbar=dict(title="detections" if col == "detections" else "per 100 km²", thickness=10, len=.8),
            customdata=np.stack([allD.province, allD.detections, allD.per_100_km2], axis=1),
            hovertemplate="<b>%{location}</b>, %{customdata[0]}<br>%{customdata[1]:,.0f} detections<br>"
                          "%{customdata[2]:,.0f} per 100 km²<extra></extra>"))
        sel = {"type": "FeatureCollection",
               "features": [f for f in GEO["features"] if f["properties"]["district"] == st.session_state.district]}
        fig.add_trace(go.Choropleth(geojson=sel, featureidkey="properties.district",
                                    locations=[st.session_state.district], z=[1], showscale=False,
                                    colorscale=[[0, "rgba(0,0,0,0)"], [1, "rgba(0,0,0,0)"]],
                                    marker=dict(line=dict(width=3, color=INK)), hoverinfo="skip"))
        fig.update_geos(fitbounds=False, visible=False, projection_type="mercator", bgcolor="white",
                    lonaxis_range=[80.0, 88.3], lataxis_range=[26.3, 30.5])
        fig.update_layout(height=400, margin=dict(l=0, r=0, t=10, b=0), dragmode=False,
                          title=dict(text=""))
        ev = st.plotly_chart(fig, width="stretch", config=GCFG, on_select="rerun", selection_mode="points", key="map")
        pts = ev.selection.points if ev and ev.selection else []
        if pts:
            loc = pts[0].get("location")
            if loc and loc != st.session_state.get("_last_map_click"):
                st.session_state._last_map_click = loc
                st.session_state.district = loc
                st.session_state.district_box = loc
                st.rerun()
        st.caption("Click a district on the map, or a bar on the right, to see its profile below.")
    with b:
        t10 = DT.sort_values(col, ascending=False).head(10).iloc[::-1]
        fig = go.Figure(go.Bar(y=t10.district, x=t10[col], orientation="h",
                               marker_color=[FIRE if d == st.session_state.district else GREY for d in t10.district],
                               text=[f"{v:,.0f}" for v in t10[col]], textposition="outside", cliponaxis=False,
                               hovertemplate="%{y}: %{x:,.0f}<extra></extra>"))
        fig.update_layout(title="Top 10 districts" + (" per 100 km²" if col != "detections" else ""), height=430,
                          xaxis=dict(visible=False), yaxis=dict(showgrid=False), margin=dict(r=60))
        ev2 = st.plotly_chart(fig, width="stretch", config=CFG, on_select="rerun", selection_mode="points", key="top10")
        pts = ev2.selection.points if ev2 and ev2.selection else []
        if pts:
            loc = pts[0].get("y")
            if loc and loc != st.session_state.get("_last_bar_click"):
                st.session_state._last_bar_click = loc
                st.session_state.district = loc
                st.session_state.district_box = loc
                st.rerun()

    a, b = st.columns(2)
    with a:
        fig = go.Figure(go.Scatter(x=np.arange(1, len(cum) + 1), y=cum.values * 100, mode="lines",
                                   line=dict(color=INK, width=2), customdata=DT.district,
                                   hovertemplate="Top %{x} districts (up to %{customdata}) = %{y:.0f}%<extra></extra>"))
        for n, p in [(N50, 50), (int((cum < .8).sum() + 1), 80)]:
            fig.add_shape(type="line", x0=0, x1=n, y0=p, y1=p, line=dict(color=FIRE, dash="dot", width=1))
            fig.add_shape(type="line", x0=n, x1=n, y0=0, y1=p, line=dict(color=FIRE, dash="dot", width=1))
            fig.add_annotation(x=n, y=p, text=f"{n} districts = {p}%", showarrow=False, xanchor="left", xshift=6,
                               yshift=-10, font=dict(color=FIRE))
        fig.update_layout(title="Fires pile up in a few districts", height=340, yaxis=dict(range=[0, 102], title="cumulative share (%)"),
                          xaxis_title="districts, ranked from most to fewest fires")
        st.plotly_chart(fig, width="stretch", config=CFG)
    with b:
        yd = F.groupby(["year", "district"], observed=True).size().rename("n").reset_index()
        yd["rank"] = yd.groupby("year").n.rank(ascending=False, method="first")
        chronic = yd[yd["rank"] <= 10].groupby("district").size().sort_values(ascending=False).head(12)
        mat = yd[yd.district.isin(chronic.index)].pivot(index="district", columns="year", values="rank") \
            .reindex(index=chronic.index, columns=range(yr[0], yr[1] + 1))
        z = np.where(mat.values <= 10, 1.0, 0.0)
        fig = go.Figure(go.Heatmap(z=z, x=[str(c) for c in mat.columns], y=mat.index, colorscale=[[0, "#f1f1f1"], [1, FIRE]],
                                   showscale=False, xgap=2, ygap=2, text=np.where(np.isnan(mat.values), "", mat.values.astype("float").round(0).astype(str)),
                                   customdata=np.nan_to_num(mat.values, nan=0),
                                   hovertemplate="%{y}, %{x}: rank %{customdata:.0f}<extra></extra>"))
        fig.update_layout(title="Same places, every year: red = in the national top 10", height=340,
                          yaxis=dict(autorange="reversed", showgrid=False, type="category"), xaxis=dict(tickangle=-45, ticks="", type="category"))
        st.plotly_chart(fig, width="stretch", config=CFG)

    # ---------- district drill-down ----------
    if st.session_state.get("district_box") not in set(DT.district):
        st.session_state.district_box = st.session_state.district
    d = st.selectbox("District profile", list(DT.district), key="district_box")
    if d != st.session_state.district:
        st.session_state.district = d
        st.rerun()
    row = DT[DT.district == d].iloc[0]
    D = F[F.district == d]
    yrs_top = int(chronic.get(d, 0)) if d in chronic.index else int((yd[(yd.district == d)]["rank"] <= 10).sum())
    st.subheader(f"{d}, {row.province} province")
    c = st.columns(5)
    kpi(c[0], "Detections", fmt(row.detections))
    kpi(c[1], "Rank in Nepal", f"{DT.index[DT.district == d][0] + 1} of {len(DT)}")
    kpi(c[2], "Share of Nepal", f"{row.share:.1f}%")
    kpi(c[3], "Per 100 km²", fmt(row.per_100_km2), f"area {fmt(AREA[d])} km²")
    kpi(c[4], "Years in top 10", f"{yrs_top} of {NYEARS}")
    a, b = st.columns(2)
    with a:
        dy = D.groupby("year").size().reindex(range(yr[0], yr[1] + 1), fill_value=0)
        fig = go.Figure(go.Bar(x=dy.index, y=dy.values, marker_color=FIRE,
                               hovertemplate="%{x}: %{y:,}<extra></extra>"))
        fig.update_layout(title=f"{d}: detections per year", height=300, xaxis=dict(dtick=1, tickangle=-45))
        st.plotly_chart(fig, width="stretch", config=CFG)
    with b:
        dm = D.groupby("month").size().reindex(range(1, 13), fill_value=0)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=MONTHS, y=ms.values * 100, mode="lines", line=dict(color=GREY, width=2),
                                 hovertemplate="Nepal, %{x}: %{y:.0f}%<extra></extra>"))
        fig.add_trace(go.Scatter(x=MONTHS, y=dm.values / max(dm.sum(), 1) * 100, mode="lines+markers",
                                 line=dict(color=FIRE, width=2.5), hovertemplate=d + ", %{x}: %{y:.0f}%<extra></extra>"))
        fig.add_annotation(x="Jun", y=ms.loc[6] * 100, text="Nepal", showarrow=False, xanchor="left", yshift=12, font=dict(color="#777"))
        fig.update_layout(title=f"When {d} burns, compared with Nepal (% of fires)", height=300, yaxis_title="% of the year's fires")
        st.plotly_chart(fig, width="stretch", config=CFG)

# ======================================================================
# 4. WHY + WHAT TO DO
# ======================================================================
with tabs[3]:
    py = F.groupby(["year", "province"], observed=True).size().unstack(fill_value=0).reindex(range(yr[0], yr[1] + 1), fill_value=0)
    idx = py / py.mean() * 100
    nat = by_year / by_year.mean() * 100
    corr = (F.groupby(["year", "district"], observed=True).size().unstack(fill_value=0)
            .reindex(range(yr[0], yr[1] + 1), fill_value=0))
    r = corr.corrwith(corr.sum(axis=1)).median() if NYEARS >= 4 else np.nan
    st.header("Bad years hit the whole country at once, which points to the weather")
    a, b = st.columns([1.5, 1])
    with a:
        fig = go.Figure()
        for p in idx.columns:
            fig.add_trace(go.Scatter(x=idx.index, y=idx[p], mode="lines", line=dict(color=GREY, width=1.2),
                                     hovertemplate=p + ", %{x}: %{y:.0f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=nat.index, y=nat.values, mode="lines+markers", line=dict(color=FIRE, width=3),
                                 hovertemplate="Nepal, %{x}: %{y:.0f}<extra></extra>"))
        fig.add_hline(y=100, line=dict(color="#999", width=1, dash="dot"))
        fig.add_annotation(x=nat.index[-1], y=nat.iloc[-1], text="Nepal", showarrow=False, xanchor="left", xshift=8, font=dict(color=FIRE))
        fig.add_annotation(x=nat.index[0], y=100, text="normal year = 100", showarrow=False, yshift=10, xanchor="left", font=dict(color="#777", size=11))
        fig.update_layout(title="Each province's fires as an index (its own average = 100). Grey = provinces", height=380,
                          xaxis=dict(dtick=1, tickangle=-45), yaxis_title="index")
        st.plotly_chart(fig, width="stretch", config=CFG)
    with b:
        if not np.isnan(r):
            kpi(st, "How closely districts follow the national total", f"r = {r:.2f}",
                "median correlation between each district's yearly fires and Nepal's")
        st.markdown("""
When Nepal has a bad year, almost every district has a bad year at the same time. Local causes cannot do that. A **national driver** can, and the clearest one is **weather**.

<div class="box"><b>2021, a record year.</b> Nepal got about 75% less rain than normal in winter. Dry leaves and grass caught fire easily, smoke made Kathmandu's air hazardous, and schools closed.</div>

**People start fires; dry weather spreads them.** Officials estimate only 10–15% of Nepal's forest fires start naturally. Most come from burning to clear land, grazing, hunting and carelessness.
""", unsafe_allow_html=True)
        st.markdown('<p class="note">Sources: PreventionWeb / Thomson Reuters Foundation (Apr 2021); '
                    'The Kathmandu Post (31 Mar 2021).</p>', unsafe_allow_html=True)

    st.header("Most fires are small; a few are very intense")
    a, b = st.columns([1.4, 1])
    with a:
        bins = np.logspace(np.log10(.1), np.log10(max(F.frp.max(), 1)), 45)
        fig = go.Figure()
        for dn, colr, name in [("N", GREY, "night pass (~1:30 am)"), ("D", FIRE, "day pass (~1:30 pm)")]:
            h, e = np.histogram(F.loc[F.daynight == dn, "frp"], bins=bins)
            fig.add_trace(go.Bar(x=np.sqrt(e[:-1] * e[1:]), y=h, marker_color=colr, opacity=.85, name=name, width=np.diff(e),
                                 hovertemplate=name + "<br>%{x:.1f} MW: %{y:,} detections<extra></extra>"))
        fig.update_layout(barmode="overlay", title="Fire intensity (Fire Radiative Power, log scale)", height=330,
                          xaxis=dict(type="log", title="MW"), yaxis_title="detections", showlegend=True,
                          legend=dict(x=.99, y=.98, xanchor="right", yanchor="top", bgcolor="rgba(255,255,255,.8)"))
        st.plotly_chart(fig, width="stretch", config=CFG)
        md = F.groupby("daynight", observed=True).frp.median()
        st.markdown(f'<p class="note">Median day fire {md.get("D", np.nan):.1f} MW vs night {md.get("N", np.nan):.1f} MW. '
                    'Night passes mostly catch fires still smouldering from the day.</p>', unsafe_allow_html=True)
    with b:
        big = F.nlargest(8, "frp")[["date", "district", "frp"]]
        big["date"] = big.date.dt.strftime("%d %b %Y")
        st.markdown("**The most intense detections**")
        st.dataframe(big.rename(columns={"date": "Date", "district": "District", "frp": "FRP (MW)"}),
                     hide_index=True, width="stretch",
                     column_config={"FRP (MW)": st.column_config.NumberColumn(format="%.0f")})

    st.header("Where to act first")
    yd = F.groupby(["year", "district"], observed=True).size().rename("n").reset_index()
    yd["rank"] = yd.groupby("year").n.rank(ascending=False, method="first")
    top_years = yd[yd["rank"] <= 10].groupby("district").size()
    pr = DT.copy()
    pr["per_year"] = pr.detections / NYEARS
    pr["years_top10"] = pr.district.map(top_years).fillna(0).astype(int)
    pk = F.groupby(["district", "month"], observed=True).size().reset_index(name="n").sort_values("n").groupby("district").tail(1)
    pr["peak_month"] = pr.district.map(pk.set_index("district").month).map(lambda m: MONTHS[int(m) - 1])
    dens_rank = pr.per_100_km2.rank(ascending=False)
    pr["priority"] = np.select([pr.years_top10 >= NYEARS * .7, (pr.years_top10 >= NYEARS * .35) | (dens_rank <= 12)],
                               ["1: chronic hotspot", "2: frequent / dense"], "3: watch")
    show = pr.sort_values(["priority", "detections"], ascending=[True, False]).head(15)
    st.dataframe(show[["priority", "district", "province", "per_year", "per_100_km2", "years_top10", "peak_month"]],
                 hide_index=True, width="stretch", height=420,
                 column_config={"priority": "Priority", "district": "District", "province": "Province",
                                "per_year": st.column_config.ProgressColumn("Detections per year", format="%.0f",
                                                                            min_value=0, max_value=float(pr.per_year.max())),
                                "per_100_km2": st.column_config.NumberColumn("Per 100 km²", format="%.0f"),
                                "years_top10": st.column_config.NumberColumn(f"Years in top 10 (of {NYEARS})"),
                                "peak_month": "Peak month"})
    st.markdown('<p class="note">Priority 1 = in the national top 10 in at least 70% of years. '
                'Priority 2 = top 10 in at least 35% of years, or among the 12 densest districts.</p>', unsafe_allow_html=True)

    st.subheader("Recommendations")
    rec = st.columns(4)
    recs = [("Prepare before March", "Most fires come in March to May, with the peak in April. Clear fire lines, hire seasonal crews and run awareness campaigns in February."),
            ("Focus on chronic districts", f"Half of all fires are in {N50} districts, and the same ones lead every year. Put crews, equipment and community forest training there first."),
            ("Use the winter rain as an early warning", "Bad years follow dry winters across the whole country. When December–February rainfall is low, raise the alert level for the spring."),
            ("Turn satellite data into daily alerts", "NASA FIRMS data is free and arrives within hours. Linking it to district forest offices and SMS alerts costs little.")]
    for col_, (t, txt) in zip(rec, recs):
        col_.markdown(f"**{t}**")
        col_.markdown(txt)

# ======================================================================
# 5. FIRE MAP
# ======================================================================
with tabs[4]:
    st.header("Explore every detection")
    mode = st.segmented_control("View", ["Fire density", "Play a fire season", "One week, every fire"],
                                default="Fire density")

    def grid(frame, km):
        step = km / 100  # ~1 degree = 100 km here
        g = frame.assign(lo=(frame.longitude / step).round() * step, la=(frame.latitude / step).round() * step)
        return g.groupby(["lo", "la"]).size().rename("n").reset_index()

    if mode == "Play a fire season":
        a, b = st.columns([1, 3.2])
        with a:
            years_av = sorted(F.year.unique())
            py_ = st.selectbox("Year", years_av, index=years_av.index(int(by_year.idxmax())))
            st.markdown('<p class="note">Press play. Each frame is one week from January to June. '
                        'Squares are 10 km; darker = more fires that week. Watch the season build in March, '
                        'explode in April and die out with the first rains in May.</p>', unsafe_allow_html=True)
        with b:
            FY = F[(F.year == py_) & (F.month <= 6)]
            wk_start = FY.date - pd.to_timedelta((FY.date.dt.dayofweek + 1) % 7, unit="D")
            FY = FY.assign(week=wk_start.where(wk_start >= pd.Timestamp(py_, 1, 1), pd.Timestamp(py_, 1, 1)))
            g = FY.assign(lo=(FY.longitude / .1).round() * .1, la=(FY.latitude / .1).round() * .1) \
                .groupby(["week", "lo", "la"]).size().rename("n").reset_index()
            weeks = sorted(g.week.unique())
            cmax = float(np.log10(g.n.max() + 1)) if len(g) else 1

            def sc(w):
                gw = g[g.week == w]
                return go.Scattergeo(lon=gw.lo, lat=gw.la, mode="markers",
                                     marker=dict(symbol="square", size=7, color=np.log10(gw.n + 1), colorscale=SCALE,
                                                 cmin=0, cmax=cmax, showscale=False, line=dict(width=0)),
                                     customdata=gw.n, hovertemplate="%{customdata} detections<extra></extra>")
            fig = base_map(go.Figure(), 440)
            if weeks:
                fig.add_trace(sc(weeks[0]))
                tot = FY.groupby("week").size()
                fig.frames = [go.Frame(data=[sc(w)], traces=[1], name=str(pd.Timestamp(w).date()),
                                       layout=dict(title=dict(text=f"Week of {pd.Timestamp(w):%d %b %Y}: {fmt(tot.get(w, 0))} detections")))
                              for w in weeks]
                fig.update_layout(
                    title=f"Week of {pd.Timestamp(weeks[0]):%d %b %Y}: {fmt(tot.get(weeks[0], 0))} detections",
                    updatemenus=[dict(type="buttons", x=0, y=-.02, xanchor="left", yanchor="top", direction="left",
                                      buttons=[dict(label="Play", method="animate",
                                                    args=[None, dict(frame=dict(duration=550, redraw=True), fromcurrent=True, transition=dict(duration=0))]),
                                               dict(label="Pause", method="animate",
                                                    args=[[None], dict(mode="immediate", frame=dict(duration=0, redraw=False))])])],
                    sliders=[dict(x=.12, len=.88, y=-.02, currentvalue=dict(visible=False),
                                  steps=[dict(label=f"{pd.Timestamp(w):%d %b}", method="animate",
                                              args=[[str(pd.Timestamp(w).date())], dict(mode="immediate", frame=dict(duration=0, redraw=True))])
                                         for w in weeks])])
            st.plotly_chart(fig, width="stretch", config=GCFG)
    elif mode == "One week, every fire":
        a, b = st.columns([1, 3.2])
        with a:
            years_av = sorted(F.year.unique())
            ry = st.selectbox("Year", years_av, index=years_av.index(int(by_year.idxmax())), key="wy")
            FY = F[F.year == ry]
            weeks = FY.groupby(FY.date.dt.to_period("W-SAT")).size()
            wlabels = [f"{p.start_time:%d %b}" for p in weeks.index]
            wk = st.select_slider("Week starting", wlabels, value=wlabels[int(np.argmax(weeks.values))])
            per = weeks.index[wlabels.index(wk)]
            W = FY[FY.date.dt.to_period("W-SAT") == per]
            kpi(st, "Detections this week", fmt(len(W)))
            st.markdown('<p class="note">Each dot is one 375 m fire pixel. Colour = intensity (Fire Radiative Power). '
                        'Hover a dot for its district, date and intensity.</p>', unsafe_allow_html=True)
        with b:
            fig = base_map(go.Figure(), 440)
            W = W.sort_values("frp")
            fig.add_trace(go.Scattergeo(lon=W.longitude, lat=W.latitude, mode="markers",
                                        marker=dict(size=4, color=np.log10(W.frp.clip(lower=.1)), colorscale=SCALE,
                                                    cmin=-.5, cmax=2, line=dict(width=0), opacity=.85,
                                                    colorbar=dict(title="FRP (MW)", thickness=10, len=.6,
                                                                  tickvals=[0, 1, 2], ticktext=["1", "10", "100"])),
                                        customdata=np.stack([W.district, W.date.dt.strftime("%d %b %Y"), W.frp.round(1)], axis=1),
                                        hovertemplate="%{customdata[0]}<br>%{customdata[1]}<br>%{customdata[2]} MW<extra></extra>"))
            fig.update_layout(title=f"Every detection, week of {per.start_time:%d %B %Y}")
            st.plotly_chart(fig, width="stretch", config=GCFG)
    else:
        a, b = st.columns([1, 3.2])
        with a:
            km = st.select_slider("Square size (km)", [5, 10, 20], value=10)
            st.markdown('<p class="note">Each square adds up every detection inside it, for all filters you chose. '
                        'Colour uses a log scale, so both small and very large counts stay visible. '
                        'Fires follow the Chure (Siwalik) hills and inner Terai valleys, below the high mountains.</p>',
                        unsafe_allow_html=True)
        with b:
            g = grid(F, km)
            fig = base_map(go.Figure(), 440)
            mx = float(np.log10(g.n.max()))
            fig.add_trace(go.Scattergeo(lon=g.lo, lat=g.la, mode="markers",
                                        marker=dict(symbol="square", size={5: 4, 10: 7, 20: 13}[km], color=np.log10(g.n),
                                                    colorscale=SCALE, cmin=0, cmax=mx, line=dict(width=0),
                                                    colorbar=dict(title="detections", thickness=10, len=.6,
                                                                  tickvals=list(range(0, int(mx) + 1)),
                                                                  ticktext=[f"{10**k:,}" for k in range(0, int(mx) + 1)])),
                                        customdata=g.n, hovertemplate="%{customdata:,} detections<extra></extra>"))
            fig.update_layout(title=f"Where fires cluster: detections per {km} km square")
            st.plotly_chart(fig, width="stretch", config=GCFG)

# ======================================================================
# 6. 3D VIEWS
# ======================================================================
LON0, LON1, LAT0, LAT1 = 80.0, 88.3, 26.3, 30.5  # same frame as the flat maps


@st.cache_resource
def province_rings():
    """Province outlines: a list of polygons, each a list of closed (n, 2) lon/lat rings."""
    geo = json.loads((ROOT / "data/geo/provinces.geojson").read_text())
    polys = []
    for f in geo["features"]:
        g = f["geometry"]
        parts = {"Polygon": [g["coordinates"]], "MultiPolygon": g["coordinates"]}.get(g["type"], [])
        for p in parts:
            rings = [np.asarray(r, dtype=float)[:, :2] for r in p]
            polys.append([r if np.allclose(r[0], r[-1]) else np.vstack([r, r[:1]]) for r in rings])
    return polys


@st.cache_resource
def border_lines():
    """All province rings in one line, with None between rings, for a single Scatter3d trace."""
    xs, ys = [], []
    for poly in province_rings():
        for r in poly:
            xs += r[:, 0].tolist() + [None]
            ys += r[:, 1].tolist() + [None]
    return xs, ys


@st.cache_resource
def nepal_mask(step=.1):
    """True where a grid cell's centre lies inside Nepal. Ray casting, even-odd rule within each polygon."""
    lo_c = LON0 + step * (np.arange(round((LON1 - LON0) / step)) + .5)
    la_c = LAT0 + step * (np.arange(round((LAT1 - LAT0) / step)) + .5)
    px, py = [v.ravel() for v in np.meshgrid(lo_c, la_c)]
    inside = np.zeros(px.size, bool)
    for poly in province_rings():
        odd = np.zeros(px.size, bool)
        for r in poly:
            x1, y1, x2, y2 = r[:-1, :1], r[:-1, 1:], r[1:, :1], r[1:, 1:]  # each edge (n, 1) against all points
            with np.errstate(divide="ignore", invalid="ignore"):
                hit = ((y1 > py) != (y2 > py)) & (px < x1 + (py - y1) * (x2 - x1) / (y2 - y1))
            odd ^= hit.sum(axis=0) % 2 == 1
        inside |= odd
    return inside.reshape(la_c.size, lo_c.size), lo_c, la_c


def borders3d():
    xs, ys = border_lines()
    return go.Scatter3d(x=xs, y=ys, z=[None if v is None else 0 for v in xs], mode="lines",
                        line=dict(color="#9a9a9a", width=2), hoverinfo="skip")


def map_scene(z_ratio):
    """Hidden axes, white background, Nepal seen from the south."""
    hide = dict(visible=False, showbackground=False, showgrid=False, zeroline=False, showspikes=False)
    return dict(xaxis=dict(hide, range=[LON0, LON1]), yaxis=dict(hide, range=[LAT0, LAT1]), zaxis=hide,
                aspectmode="manual", aspectratio=dict(x=2.6, y=1.3, z=z_ratio), bgcolor="white",
                camera=dict(eye=dict(x=.15 * 1.4, y=-1.75 * 1.4, z=1.15 * 1.4),  # from the south, pulled back
                            center=dict(x=0, y=0, z=-.15)))                        # so all of Nepal fits


def log_bar(vmax):
    """Colourbar for colour = log10(count + 1), labelled in plain counts."""
    vals = [v for v in (1, 10, 100, 1000) if v <= max(vmax, 1)]
    return dict(title="detections", thickness=10, len=.6,
                tickvals=[np.log10(v + 1) for v in vals], ticktext=[f"{v:,}" for v in vals])


def smooth(z, steps):
    """[1, 2, 1] / 4 kernel along both axes, `steps` times (edges padded with their own value)."""
    for _ in range(steps):
        p = np.pad(z, 1, mode="edge")
        p = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4
        z = (p[:, :-2] + 2 * p[:, 1:-1] + p[:, 2:]) / 4
    return z


with tabs[5]:
    st.header("Nepal's fire belt in three dimensions")
    st.markdown('<p class="note">Drag to rotate, scroll to zoom. These views are for exploring and presenting. '
                'For exact comparisons use the flat maps and charts, because 3D perspective can make far objects '
                'look smaller than they are.</p>', unsafe_allow_html=True)
    view = st.segmented_control("View", ["Fire columns on the map", "Fire landscape", "Season ridges"],
                                default="Fire columns on the map", key="view3d") or "Fire columns on the map"
    yrs = str(yr[0]) if yr[0] == yr[1] else f"{yr[0]}–{yr[1]}"
    a, b = st.columns([1, 3.2])

    if view == "Fire columns on the map":
        with a:
            km = st.select_slider("Column size (km)", [10, 15, 20], value=15, key="col3d_km")
            hmode = st.radio("Column height", ["True counts", "Log scale"], key="col3d_h")
            st.markdown('<p class="note">Each column is one square. Its height and colour show how many detections '
                        'fell inside it, for all filters you chose. The tallest columns line the Chure (Siwalik) hills '
                        'and inner Terai, below the high mountains.</p>', unsafe_allow_html=True)
            if hmode == "Log scale":
                st.markdown('<p class="note">Log scale lets small columns show, but each extra step of height '
                            'means about ten times more fires.</p>', unsafe_allow_html=True)
        with b:
            step = km / 100  # ~1 degree = 100 km here
            nx, ny = int(np.ceil((LON1 - LON0) / step)), int(np.ceil((LAT1 - LAT0) / step))
            ix = np.clip(((F.longitude.to_numpy(float) - LON0) // step).astype(int), 0, nx - 1)
            iy = np.clip(((F.latitude.to_numpy(float) - LAT0) // step).astype(int), 0, ny - 1)
            cell, n = np.unique(iy * nx + ix, return_counts=True)  # non-empty cells only
            x0 = LON0 + (cell % nx) * step + step * .06            # small gap so columns read separately
            y0 = LAT0 + (cell // nx) * step + step * .06
            x1, y1 = x0 + step * .88, y0 + step * .88
            h = n.astype(float) if hmode == "True counts" else np.log10(n + 1)
            z0 = np.zeros_like(h)
            # 8 corners per cell (bottom ring, then top ring) and 12 triangles, all cells at once
            X = np.stack([x0, x1, x1, x0, x0, x1, x1, x0], axis=1).ravel()
            Y = np.stack([y0, y0, y1, y1, y0, y0, y1, y1], axis=1).ravel()
            Z = np.stack([z0, z0, z0, z0, h, h, h, h], axis=1).ravel()
            tri = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],    # bottom, top
                            [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],    # south, east
                            [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])   # north, west
            T = (tri[None] + 8 * np.arange(len(n))[:, None, None]).reshape(-1, 3)
            fig = go.Figure(go.Mesh3d(
                x=X, y=Y, z=Z, i=T[:, 0], j=T[:, 1], k=T[:, 2],
                intensity=np.repeat(np.log10(n + 1), 8), intensitymode="vertex", colorscale=SCALE,
                cmin=0, cmax=float(np.log10(n.max() + 1)), colorbar=log_bar(n.max()), flatshading=True,
                lighting=dict(ambient=.65, diffuse=.55, specular=.05, roughness=.9, fresnel=.05),
                lightposition=dict(x=-2000, y=-4000, z=6000),
                text=np.repeat([fmt(v) for v in n], 8), hovertemplate="%{text} detections<extra></extra>"))
            fig.add_trace(borders3d())
            fig.update_layout(title=f"Fire detections per {km} km square, {yrs}", height=600,
                              margin=dict(l=0, r=0, t=40, b=0), scene=map_scene(.55), uirevision=view)
            st.plotly_chart(fig, width="stretch", config=CFG)

    elif view == "Fire landscape":
        with a:
            sm = st.slider("Smoothing", 0, 3, 1, key="land3d_s",
                           help="Each step averages every square with its neighbours (a 1-2-1 kernel).")
            st.markdown('<p class="note">Fires counted on a 0.1° grid (about 10 km) and drawn as a landscape: '
                        'height and colour = log of detections, so the hills stand out without one peak flattening '
                        'the rest. Only squares inside Nepal are drawn. Labels mark the top districts.</p>',
                        unsafe_allow_html=True)
        with b:
            inside, lo_c, la_c = nepal_mask()
            cnt, _, _ = np.histogram2d(F.latitude.to_numpy(float), F.longitude.to_numpy(float),
                                       bins=[np.r_[la_c - .05, la_c[-1] + .05], np.r_[lo_c - .05, lo_c[-1] + .05]])
            z = smooth(np.log10(cnt + 1), sm)
            zs = np.where(inside, z, np.nan)
            zmax = max(float(np.nanmax(zs)), .3)
            fig = go.Figure(go.Surface(
                x=lo_c, y=la_c, z=zs, colorscale=SCALE, cmin=0, cmax=zmax, colorbar=log_bar(10 ** zmax - 1),
                customdata=cnt.T.astype(int).tolist(),  # surface hover reads customdata[x][y], i.e. z transposed
                hovertemplate="%{customdata:,.0f} detections in this square<extra></extra>",
                lighting=dict(ambient=.7, diffuse=.5, specular=.05, roughness=.9, fresnel=.05)))
            fig.add_trace(borders3d())
            # label the top 4 districts, spaced at least 1.1 degrees of longitude apart
            med = F.groupby("district", observed=True)[["longitude", "latitude"]].median()
            picked = []
            for d in DT.district:
                if d in med.index and all(abs(med.at[d, "longitude"] - med.at[p, "longitude"]) >= 1.1 for p in picked):
                    picked.append(d)
                if len(picked) == 4:
                    break
            if picked:
                lo, la = med.loc[picked, "longitude"].to_numpy(float), med.loc[picked, "latitude"].to_numpy(float)
                jx = np.clip(np.round((lo - lo_c[0]) / .1).astype(int), 0, len(lo_c) - 1)
                jy = np.clip(np.round((la - la_c[0]) / .1).astype(int), 0, len(la_c) - 1)
                fig.add_trace(go.Scatter3d(x=lo, y=la, z=z[jy, jx] + .15 * zmax, mode="text", text=picked,
                                           textposition="top center", textfont=dict(size=13, color=INK),
                                           hoverinfo="skip"))
            fig.update_layout(title=f"Nepal's fire landscape, {yrs}", height=600,
                              margin=dict(l=0, r=0, t=40, b=0), scene=map_scene(.4), uirevision=view)
            st.plotly_chart(fig, width="stretch", config=CFG)

    else:
        with a:
            st.markdown('<p class="note">Each line across is one year; height = detections per month. '
                        'A ridge rises every spring and peaks in April. The tallest peaks are 2016 and 2021, '
                        'the years after very dry winters.</p>', unsafe_allow_html=True)
        with b:
            rg = F.groupby(["year", "month"]).size().unstack(fill_value=0).reindex(
                index=range(yr[0], yr[1] + 1), columns=range(1, 13), fill_value=0)
            if len(rg) < 2:
                st.info("Season ridges need at least two years. Widen the year range in the sidebar.")
            else:
                axis = dict(showbackground=False, gridcolor="#e6e6e6", zeroline=False, showspikes=False, title="")
                fig = go.Figure(go.Surface(
                    x=np.arange(1, 13), y=rg.index.to_numpy(), z=rg.to_numpy(), colorscale=SCALE, cmin=0,
                    colorbar=dict(title="detections", thickness=10, len=.6),
                    customdata=[[m] * len(rg) for m in MONTHS],  # indexed [month][year]: surface hover transposes z
                    hovertemplate="%{customdata} %{y}: %{z:,.0f} detections<extra></extra>",
                    contours=dict(x=dict(show=True, start=1, end=12, size=1, color="white", width=1, highlight=False),
                                  y=dict(show=True, start=yr[0], end=yr[1], size=1, color="white", width=2,
                                         highlight=False),
                                  z=dict(highlight=False)),
                    lighting=dict(ambient=.7, diffuse=.5, specular=.05, roughness=.9, fresnel=.05)))
                fig.update_layout(
                    title=f"Fire detections per month, {yrs}", height=600, margin=dict(l=0, r=0, t=40, b=0),
                    uirevision=view,
                    scene=dict(xaxis=dict(axis, tickvals=list(range(1, 13)), ticktext=MONTHS),
                               yaxis=dict(axis, dtick=1 if len(rg) <= 8 else 2), zaxis=dict(axis, title="detections"),
                               aspectmode="manual", aspectratio=dict(x=1.8, y=1.5, z=.8), bgcolor="white",
                               camera=dict(eye=dict(x=-.9 * 1.15, y=-1.9 * 1.15, z=1.0 * 1.15),
                                           center=dict(x=0, y=0, z=-.3))))
                st.plotly_chart(fig, width="stretch", config=CFG)

# ======================================================================
# 7. METHOD AND LIMITS
# ======================================================================
with tabs[6]:
    a, b = st.columns(2)
    with a:
        st.header("How we built this")
        st.markdown("""
1. **Data:** NASA FIRMS VIIRS active fires for Nepal, 2012–2025, from two satellites: 682,887 rows and 15 columns.
2. **Quality checks:** no missing values or duplicates. We found 92 non-vegetation hot spots and 70,384 low-confidence points.
3. **Cleaning:** kept vegetation fires only and flagged low confidence (you can switch it on). Converted UTC to Nepal time (UTC+5:45).
4. **Spatial join:** placed every point in one of 77 districts. 13,994 points within 4 km of a border went to the nearest district.
5. **Fair comparison:** about 50% of Suomi NPP detections (2019–2025) are also seen by NOAA-20, so trends use Suomi NPP only.
6. **Tools:** Python, pandas and GeoPandas for preparation (see the notebook), and Streamlit and Plotly for this app.
""")
        st.header("Design choices")
        st.markdown("""
- **Overview first, zoom and filter, then details on demand** (Shneiderman): headline numbers, then filters, map clicks and district profiles.
- **Data-ink ratio:** no 3D or decoration, light gridlines, direct labels instead of legends where possible.
- **Preattentive colour:** one red marks what matters, and everything else is grey.
- **Colour-blind safe:** ColorBrewer yellow-orange-red, a light-to-dark sequential scale that colour-blind viewers can read and that still works in greyscale.
- **Gestalt:** related charts sit side by side (proximity), and the same colour means the same thing everywhere (similarity).
- **Honest scales:** bars start at zero. A per-area option corrects for district size. A warning appears when both satellites are counted.
- **Titles state the finding**, so the chart and the message are read together.
- **3D used with care:** the 3D tab is for exploring and presenting. Exact comparisons stay on the flat charts, because perspective distorts size.
""")
    with b:
        st.header("Limits and possible bias")
        st.markdown("""
- **Detections are not fires or burned area.** One fire can make many detections, and can be seen on several days.
- **Missed fires.** Clouds, thick smoke and dense tree cover hide small fires, so the counts are a minimum.
- **Only two snapshots a day.** The satellites pass at about 1:30 pm and 1:30 am, so short fires between passes are missed.
- **No cause in the data.** Satellites see heat, not who lit the fire. Statements about causes come from outside reports.
- **Size bias.** Big districts collect more fires simply because they are big. Use the per-100 km² view.
- **Boundary edges.** Points on a border were given to the nearest district.
""")
        st.header("Download")
        out = F.groupby(["year", "month", "province", "district"], observed=True).agg(
            detections=("frp", "size"), median_frp=("frp", "median")).reset_index()
        st.download_button("Download filtered data (CSV, by district and month)", out.to_csv(index=False).encode(),
                           "nepal_fires_filtered.csv", "text/csv")