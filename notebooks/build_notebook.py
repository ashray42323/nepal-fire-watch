"""Builds 01_fire_analysis.ipynb. Run from the notebooks/ folder."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Nepal Fire Watch: 14 Years of Forest Fires Seen from Space
**DCS 402 Big Data Analytics & Visualization, Final Project. Notebook 1: data preparation and analysis**

### The problem
Every spring, smoke from forest fires covers large parts of Nepal. In 2021, schools closed and Kathmandu's air quality reached "hazardous". Fire services and forest offices have limited people and money. They need to know **when** to prepare, **where** to send resources, and **whether the problem is getting worse**.

### Questions this analysis answers
1. **When** do fires happen, and is the season changing?
2. **Is it getting worse** from year to year?
3. **Where** are fires concentrated? Are the same places hit every year?
4. **Why** do some years burn much more than others?
5. **What should decision makers do** with this evidence?

### Audience
Officials in the Department of Forests and Soil Conservation, provincial governments, and disaster agencies.

### Data
NASA FIRMS active fire detections from the VIIRS instrument (375 m pixels), Nepal, 20 January 2012 to 31 December 2025. There are **682,887 rows** from two satellites (Suomi NPP and NOAA-20). District boundaries come from OCHA / Survey Department (77 districts, 7 provinces).
""")

code("""
import pandas as pd, numpy as np, geopandas as gpd
import matplotlib.pyplot as plt
pd.set_option('display.width', 120)

# Plain report style: little ink, no top/right frame, direct labels (data-ink ratio)
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': False, 'font.size': 10, 'axes.titlesize': 12, 'axes.titleweight': 'bold',
                     'axes.titlelocation': 'left'})
FIRE = '#b2182b'; GREY = '#bdbdbd'; INK = '#1d1d1b'
""")

md("## 1. Load the raw data")
code("""
raw = pd.read_csv('../data/raw/nepal_fires_viirs_2012_2025.zip')
print(f'{len(raw):,} rows x {raw.shape[1]} columns')
raw.head()
""")

md("""
## 2. Understand the data
Each row is **one 375 m fire pixel seen in one satellite pass**. It is not one fire: a big fire can make many rows, and the same fire can be seen again the next day or by the other satellite.
""")
code("""
dictionary = pd.DataFrame({
 'column': raw.columns,
 'type': raw.dtypes.astype(str).values,
 'example': raw.iloc[0].values,
 'unique': [raw[c].nunique() for c in raw.columns]})
dictionary['meaning'] = ['Pixel centre latitude','Pixel centre longitude','Brightness temperature, channel I4 (K)',
 'Pixel width on ground (km)','Pixel height on ground (km)','Date of pass (UTC)','Time of pass (UTC, HHMM)',
 'Satellite','Instrument (always VIIRS)','Confidence: l=low, n=nominal, h=high','Collection version',
 'Brightness temperature, channel I5 (K)','Fire Radiative Power, MW = intensity','D = day pass, N = night pass',
 '0 = vegetation fire, 2 = other static land source, 3 = offshore']
dictionary
""")

md("## 3. Data quality checks")
code("""
checks = {
 'Missing values (all columns)': int(raw.isna().sum().sum()),
 'Exact duplicate rows': int(raw.duplicated().sum()),
 'Latitude range': f"{raw.latitude.min():.2f} to {raw.latitude.max():.2f}",
 'Longitude range': f"{raw.longitude.min():.2f} to {raw.longitude.max():.2f}",
 'FRP <= 0': int((raw.frp <= 0).sum()),
 'Date range': f"{raw.acq_date.min()} to {raw.acq_date.max()}",
 'Non-vegetation rows (type 2 or 3)': int((raw.type != 0).sum()),
 'Low-confidence rows': int((raw.confidence == 'l').sum()),
}
pd.Series(checks, name='result').to_frame()
""")
code("""
print(raw.satellite.value_counts().to_string())
print('\\nFirst NOAA-20 date:', raw.loc[raw.satellite=='NOAA-20','acq_date'].min())
""")
md("""
**Finding: the two satellites see the same fires.** NOAA-20 starts only in April 2018. If we add both satellites together, every year after 2018 looks bigger only because there are two "eyes" in the sky. The check below measures how often both satellites flag the same ~1 km cell on the same day.
""")
code("""
r = raw[pd.to_datetime(raw.acq_date).dt.year >= 2019].copy()
r['cell'] = r.acq_date + '_' + (r.latitude/0.01).round().astype(int).astype(str) + '_' + (r.longitude/0.01).round().astype(int).astype(str)
snpp_cells = r.loc[r.satellite=='Suomi NPP','cell']; noaa_cells = set(r.loc[r.satellite=='NOAA-20','cell'])
overlap = snpp_cells.isin(noaa_cells).mean()
print(f'{overlap:.0%} of Suomi NPP detections (2019-2025) are also detected by NOAA-20 in the same ~1 km cell on the same day.')
""")
md("""
**Decision:** for anything compared **across years**, we count **Suomi NPP only** (it covers all 14 years). Both satellites are kept in the file. The app lets the user switch, with a warning. This avoids a misleading "fires doubled after 2018" story, the same kind of bias we studied in Week 7.
""")

md("## 4. Cleaning and feature engineering")
code("""
df = raw[raw.type == 0].copy()                       # keep vegetation fires only
print(f'Removed {len(raw)-len(df)} non-vegetation hot spots (factories, gas flares, etc.)')

df['acq_date'] = pd.to_datetime(df.acq_date)
minutes = (df.acq_time // 100) * 60 + df.acq_time % 100
df['local_time'] = df.acq_date + pd.to_timedelta(minutes + 345, unit='m')   # Nepal = UTC+5:45
df['date'] = df.local_time.dt.normalize()
df['year'] = df.local_time.dt.year
df['month'] = df.local_time.dt.month
df['doy'] = df.local_time.dt.dayofyear
df['season'] = pd.cut(df.month, [0, 2, 5, 9, 12], labels=['Winter (Jan-Feb)', 'Pre-monsoon (Mar-May)',
                                                      'Monsoon (Jun-Sep)', 'Post-monsoon (Oct-Dec)'])
df['conf_ok'] = df.confidence != 'l'                 # low confidence kept but flagged
df['snpp'] = df.satellite == 'Suomi NPP'
print(f'{len(df):,} vegetation-fire rows; {df.conf_ok.sum():,} with nominal/high confidence')
""")
md("""
**Spatial join.** The raw data has no district column, only coordinates. We place every point inside a district polygon. Points just outside the simplified border (within ~4 km) are given to the nearest district.
""")
code("""
dist = gpd.read_file('../data/geo/districts_full.geojson')
pts = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.longitude, df.latitude), crs=4326)
j = gpd.sjoin(pts, dist[['district','province','geometry']], how='left', predicate='within')
j = j[~j.index.duplicated()]
miss = j.district.isna()
print(f'{miss.sum():,} points fell on/just outside a border; assigning nearest district')
near = gpd.sjoin_nearest(pts.loc[miss].to_crs(32645), dist.to_crs(32645)[['district','province','geometry']],
                         how='left', distance_col='dist_m')
near = near[~near.index.duplicated()]
print(f'max distance to nearest district: {near.dist_m.max()/1000:.1f} km')
j.loc[near.index, ['district','province']] = near[['district','province']].values
df = pd.DataFrame(j.drop(columns=['geometry','index_right']))
assert df.district.notna().all()
""")

md("""
## 5. Analysis
From here on, the **analysis set** is: vegetation fires, nominal/high confidence, **Suomi NPP only**. This is the fair, comparable measure across all 14 years.
""")
code("""
A = df[df.conf_ok & df.snpp]
N = len(A)
print(f'Analysis set: {N:,} detections')
""")

md("### Q1. When do fires happen?")
code("""
m = A.groupby('month').size().reindex(range(1,13), fill_value=0)
share = m / N
fig, ax = plt.subplots(figsize=(8,3))
cols = [FIRE if k in (3,4,5) else GREY for k in m.index]
ax.bar(['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'], share*100, color=cols)
for x,v in enumerate(share*100):
    if v > 1: ax.text(x, v+1, f'{v:.0f}%', ha='center', fontsize=9)
ax.set_yticks([]); ax.spines['left'].set_visible(False)
ax.set_title(f'{share[[3,4,5]].sum():.0%} of all fires happen in March-May; April alone has {share[4]:.0%}')
plt.show()
""")
code("""
hm = A.groupby(['year','month']).size().unstack(fill_value=0).reindex(columns=range(1,13), fill_value=0)
fig, ax = plt.subplots(figsize=(9,4))
im = ax.imshow(hm.values, cmap='YlOrRd', aspect='auto')
ax.set_xticks(range(12), ['J','F','M','A','M','J','J','A','S','O','N','D'])
ax.set_yticks(range(len(hm)), hm.index)
plt.colorbar(im, ax=ax, label='detections', shrink=0.8)
ax.set_title('The fire season is the same band every year: late February to May')
plt.show()
""")
code("""
g = A.groupby('year').doy
timing = pd.DataFrame({'median_day': g.median(),
                       'median_date': (pd.to_datetime('2023-01-01') + pd.to_timedelta(g.median()-1, unit='D')).dt.strftime('%d %b'),
                       'season_length_days (10th-90th pct)': g.quantile(.9) - g.quantile(.1)})
timing
""")
md("""
**Reading:** in normal years, half of all fires have happened by about mid-April, and 80% fall within a window of only 35 to 75 days. 2015 and 2020 look "long" only because there were so few fires that small winter fires count for more.
""")

md("### Q2. Is it getting worse?")
code("""
y = A.groupby('year').size()
fig, ax = plt.subplots(figsize=(8,3.2))
ax.plot(y.index, y.values, color=INK, lw=1.5, marker='o', ms=4)
for yr in [2016, 2021, 2024]:
    ax.annotate(f'{yr}: {y[yr]:,}', (yr, y[yr]), xytext=(0,8), textcoords='offset points', ha='center', color=FIRE, fontsize=9)
for yr in [2015, 2020]:
    ax.annotate(f'{yr}: {y[yr]:,}', (yr, y[yr]), xytext=(0,-14), textcoords='offset points', ha='center', color='#4d4d4d', fontsize=9)
ax.set_ylim(0, y.max()*1.15); ax.set_ylabel('detections (Suomi NPP)')
ax.set_title('Bad years, not a steady rise: the worst year is 7.6x the calmest')
plt.show()
early, late = y.loc[2012:2018].mean(), y.loc[2019:2025].mean()
print(f'Average 2012-2018: {early:,.0f}   Average 2019-2025: {late:,.0f}   change: {late/early-1:+.0%}')
print(f'Worst year {y.idxmax()} ({y.max():,}), calmest {y.idxmin()} ({y.min():,}), ratio {y.max()/y.min():.1f}x')
""")
code("""
days = A.groupby('date').size().sort_values(ascending=False).head(8)
days.rename('detections').to_frame()
""")

md("### Q3. Where are fires concentrated?")
code("""
area = dist.set_index('district').area_km2
d = A.groupby(['district','province']).size().rename('detections').reset_index()
d['share_%'] = d.detections / N * 100
d['per_100_km2'] = d.detections / d.district.map(area) * 100
d.sort_values('detections', ascending=False).head(10).round(1)
""")
code("""
pr = A.groupby('province').size().sort_values()
fig, ax = plt.subplots(figsize=(7,2.8))
ax.barh(pr.index, pr/N*100, color=[FIRE if i >= len(pr)-2 else GREY for i in range(len(pr))])
for i,v in enumerate(pr/N*100): ax.text(v+0.4, i, f'{v:.0f}%', va='center', fontsize=9)
ax.set_xticks([]); ax.spines['bottom'].set_visible(False)
ax.set_title('Lumbini and Sudurpashchim, the far west, hold the most fires')
plt.show()
""")
code("""
cum = d.sort_values('detections', ascending=False).detections.cumsum() / N
n50, n80 = int((cum < .5).sum() + 1), int((cum < .8).sum() + 1)
fig, ax = plt.subplots(figsize=(7,3))
ax.plot(range(1, len(cum)+1), cum.values*100, color=INK)
for n, p in [(n50, 50), (n80, 80)]:
    ax.plot([n, n], [0, p], color=FIRE, lw=.8, ls='--'); ax.plot([0, n], [p, p], color=FIRE, lw=.8, ls='--')
    ax.text(n+1, p-6, f'{n} districts = {p}%', color=FIRE, fontsize=9)
ax.set_xlabel('districts, ranked by number of fires'); ax.set_ylabel('cumulative share (%)'); ax.set_ylim(0, 102)
ax.set_title(f'Half of all fires happen in just {n50} of 77 districts')
plt.show()
""")
code("""
yd = A.groupby(['year','district']).size().rename('n').reset_index()
yd['rank'] = yd.groupby('year').n.rank(ascending=False, method='first')
chronic = yd[yd['rank'] <= 10].groupby('district').size().sort_values(ascending=False).rename('years_in_top_10 (of 14)')
chronic.head(12).to_frame()
""")
md("""
**Reading:** the problem is not random. The same Terai and Chure (Siwalik) districts lead every year: Dang made the top 10 in all 14 years. These are low hills covered by dry sal forest, next to farmland where people burn crop waste and grass.
""")

md("### Q4. Why do some years burn much more?")
code("""
pv = yd.pivot(index='year', columns='district', values='n').fillna(0)
r = pv.corrwith(pv.sum(axis=1))
print(f'Median correlation between a district\\'s yearly fires and the national total: {r.median():.2f}')
ps = A.groupby(['year','province']).size().unstack()
fig, ax = plt.subplots(figsize=(8,3.2))
for p in ps.columns: ax.plot(ps.index, ps[p], color=GREY, lw=1)
ax.plot(ps.index, ps.mean(axis=1), color=FIRE, lw=2, label='average of 7 provinces')
ax.legend(frameon=False); ax.set_ylabel('detections')
ax.set_title('All seven provinces rise and fall together')
plt.show()
""")
md("""
**Reading:** when the country has a bad year, almost every district has a bad year at the same time. Something that works at national scale must drive this, and that points to **weather**: a dry winter and little pre-monsoon rain. In 2021, the worst year, Nepal got about 75% less winter rain than normal (news reports from the Department of Hydrology and Meteorology). **People light most fires**, through farm and grass burning and carelessness, but **dry weather decides how far they spread.**
""")
code("""
fig, ax = plt.subplots(figsize=(7,3))
bins = np.logspace(np.log10(.1), np.log10(700), 50)
for dn, c, lab in [('N', GREY, 'night pass (~1:30 am)'), ('D', FIRE, 'day pass (~1:30 pm)')]:
    ax.hist(A.loc[A.daynight==dn,'frp'], bins=bins, color=c, alpha=.8, label=lab)
ax.set_xscale('log'); ax.set_xlabel('Fire Radiative Power (MW, log scale)'); ax.legend(frameon=False)
ax.set_title('Most fires are small; day-time fires burn ~4x hotter (median)')
plt.show()
A.groupby('daynight').frp.describe(percentiles=[.5,.9,.99]).round(1)
""")

md("""
## 6. Key findings
| # | Finding | Evidence |
|---|---|---|
| 1 | Fire is a short, predictable season | 89% of detections in March-May; ~55% in April |
| 2 | Bad years, not a steady rise | Worst year 7.6x the calmest; the 2019-25 average is ~19% higher than 2012-18 |
| 3 | Fires are concentrated | 12 of 77 districts = 50% of fires; 34 = 80%; top 10 = 44% |
| 4 | Chronic hotspots | Dang in the top 10 all 14 years; Bardiya 13; Banke, Chitawan, Kailali, Surkhet 11 |
| 5 | Weather drives the bad years | District counts move with the national total (median r ≈ 0.79); 2021 followed a very dry winter |
| 6 | Most fires are small | Median FRP ≈ 2 MW; the top 1% are about 12x the median |

## 7. Limitations and possible bias
* **Detection, not area burned.** One row is one hot pixel in one satellite pass. A large fire counts many times, and a fire seen on 3 days counts 3 times.
* **Missed fires.** Clouds, smoke and thick tree cover hide small surface fires, so the counts are a lower bound.
* **Satellite timing.** The satellites pass only at about 1:30 pm and 1:30 am. "Night" detections are mostly fires still smouldering, not new fires.
* **Two satellites.** Adding both would double-count about half of the detections after 2018. We use Suomi NPP for trends.
* **Big districts look worse.** Large districts collect more fires just because they are large, so the app also shows fires per 100 km².
* **No cause in the data.** Satellites see heat, not who started a fire. Statements about causes rely on outside reports.
""")

md("## 8. Export for the interactive app")
code("""
out = df[['latitude','longitude','frp','brightness','daynight','satellite','confidence','conf_ok','snpp',
          'local_time','date','year','month','doy','district','province']].copy()
for c in ['daynight','satellite','confidence','district','province']: out[c] = out[c].astype('category')
for c in ['latitude','longitude','frp','brightness']: out[c] = out[c].astype('float32')
for c in ['year','month','doy']: out[c] = out[c].astype('int16')
out.to_parquet('../data/processed/fires_clean.parquet', index=False)
import os; print(f"{len(out):,} rows saved, {os.path.getsize('../data/processed/fires_clean.parquet')/1e6:.1f} MB")
""")

nb['cells'] = C
nb['metadata']['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, '01_fire_analysis.ipynb')
