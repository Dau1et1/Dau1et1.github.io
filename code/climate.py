from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

out = Path(__file__).resolve().parents[1] / 'assets'
out.mkdir(exist_ok=True)
raw = sm.datasets.co2.load_pandas().data
observed = raw.dropna().copy()
y = observed['co2']
weeks = (observed.index - raw.index.min()).days.to_numpy() / 7
phase = 2 * np.pi * weeks / 52.1775
# Include annual seasonality and allow the long-term trend to accelerate.
years = weeks / 52.1775
X = np.column_stack([years, years**2, np.sin(phase), np.cos(phase)])
train = observed.index.year < 1997
model = LinearRegression().fit(X[train], y[train])
pred = model.predict(X[~train])
baseline = np.full(len(pred), y[train].iloc[-1])
print(f'Raw weeks: {len(raw)}, observed: {len(observed)}, train: {train.sum()}, test: {(~train).sum()}')
print(f'MAE: {mean_absolute_error(y[~train], pred):.3f}, baseline MAE: {mean_absolute_error(y[~train], baseline):.3f}, R2: {r2_score(y[~train], pred):.3f}')
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(y[~train].index, y[~train], label='Observed', linewidth=1.3)
ax.plot(y[~train].index, pred, label='Predicted', linewidth=1.5)
ax.set(title='Atmospheric CO2: predictions for 1997–2001', xlabel='Year', ylabel='CO2 concentration (ppm)')
ax.legend()
fig.tight_layout()
fig.savefig(out / 'climate.png', dpi=150)
plt.close(fig)
