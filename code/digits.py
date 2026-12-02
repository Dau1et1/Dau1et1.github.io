from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, ConfusionMatrixDisplay
from sklearn.dummy import DummyClassifier

out = Path(__file__).resolve().parents[1] / 'assets'
out.mkdir(exist_ok=True)
data = load_digits(as_frame=True)
df = data.frame.dropna().drop_duplicates()
X = df.drop(columns='target')
y = df['target']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
model.fit(X_train, y_train)
pred = model.predict(X_test)
baseline = DummyClassifier(strategy='most_frequent').fit(X_train, y_train)
print(f'Rows: {len(df)}, train: {len(X_train)}, test: {len(X_test)}, accuracy: {accuracy_score(y_test, pred):.4f}, F1: {f1_score(y_test, pred, average="macro"):.4f}, baseline: {baseline.score(X_test, y_test):.4f}')
fig, axes = plt.subplots(2, 5, figsize=(8, 4))
for i, ax in enumerate(axes.flat):
    ax.imshow(X_test.iloc[i].to_numpy().reshape(8, 8), cmap='gray_r', vmin=0, vmax=16)
    ax.set_title(f'True: {y_test.iloc[i]} | Pred: {pred[i]}', fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
fig.suptitle('Recognizing handwritten digits: test examples')
fig.tight_layout()
fig.savefig(out / 'digits.png', dpi=150)
plt.close(fig)
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay.from_predictions(y_test, pred, cmap='Blues', colorbar=False, ax=ax)
ax.set_title('Digit recognition: test confusion matrix')
fig.tight_layout()
fig.savefig(out / 'digits_matrix.png', dpi=150)
plt.close(fig)
