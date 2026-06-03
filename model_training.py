import pickle
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "cleaned_bangalore_houses.csv"
MODEL_PATH = BASE_DIR / "model.pkl"
COLUMNS_PATH = BASE_DIR / "columns.pkl"
REQUIRED_COLUMNS = ["location", "total_sqft", "bath", "balcony", "bhk", "price"]
NUMERIC_COLUMNS = ["total_sqft", "bath", "balcony", "bhk", "price"]

print("Starting model training...")

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)
print("Dataset loaded successfully")
print("Columns:", df.columns.tolist())

missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]
if missing_columns:
    raise ValueError(f"Dataset is missing required columns: {missing_columns}")

df["location"] = df["location"].astype(str).str.strip()
for column in NUMERIC_COLUMNS:
    df[column] = pd.to_numeric(df[column], errors="coerce")

df = df.dropna(subset=["location", "total_sqft", "bath", "price", "bhk"]).copy()
df["balcony"] = df["balcony"].fillna(0)
df = df[(df["price"] > 0) & (df["total_sqft"] >= 250) & (df["bhk"] >= 1)].copy()

if 'price_per_sqft' not in df.columns:
    df['price_per_sqft'] = (df['price'] * 100000) / df['total_sqft']

print("Data prepared successfully")

location_dummies = pd.get_dummies(df['location'], drop_first=False, dtype=float)
df_model = pd.concat([df[REQUIRED_COLUMNS].drop('location', axis=1), location_dummies], axis=1)

X = df_model.drop('price', axis=1)
y = df_model['price']

print("Training data shape:", X.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Model trained successfully")
print("R2 Score:", round(r2_score(y_test, y_pred), 4))
print("MAE:", round(mean_absolute_error(y_test, y_pred), 4))

with open(MODEL_PATH, "wb") as f:
    pickle.dump(model, f)

with open(COLUMNS_PATH, "wb") as f:
    pickle.dump(X.columns.tolist(), f)

print(f"Saved model to {MODEL_PATH.name}")
print(f"Saved columns to {COLUMNS_PATH.name}")
