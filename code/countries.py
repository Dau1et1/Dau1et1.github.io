from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import plotly.express as px
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

out = Path(__file__).resolve().parents[1] / 'assets'
out.mkdir(exist_ok=True)
raw = px.data.gapminder()
df = raw.loc[raw['year'].eq(2007), ['country', 'lifeExp', 'gdpPercap']].dropna().drop_duplicates().copy()
X = df[['lifeExp', 'gdpPercap']].copy()
X['gdpPercap'] = np.log10(X['gdpPercap'])
scaled = StandardScaler().fit_transform(X)
scores = {}
models = {}
for k in range(2, 6):
    model = KMeans(n_clusters=k, random_state=42, n_init=10).fit(scaled)
    scores[k] = silhouette_score(scaled, model.labels_)
    models[k] = model
best_k = max(scores, key=scores.get)
df['cluster'] = models[best_k].labels_
print(f'Raw shape: {raw.shape}, countries: {len(df)}, scores: {scores}')
print(df.groupby('cluster').agg(countries=('country', 'size'), life_expectancy=('lifeExp', 'mean'), gdp=('gdpPercap', 'median')).round(1))
fig, ax = plt.subplots(figsize=(7, 4.5))
for c, group in df.groupby('cluster'):
    ax.scatter(group['gdpPercap'], group['lifeExp'], label=f'Cluster {c+1}', alpha=0.8, s=32)
ax.set_xscale('log')
ax.set(title='Country groups in 2007', xlabel='GDP per capita (US dollars, log scale)', ylabel='Life expectancy (years)')
ax.legend()
fig.tight_layout()
fig.savefig(out / 'countries.png', dpi=140)
plt.close(fig)
