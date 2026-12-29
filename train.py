
from pathlib import Path
import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

DATA_PATH = Path("Crop_recommendation.csv")

def make_model(features):
    preprocessing = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), features)
    ])

    return Pipeline([
        ("preprocessor", preprocessing),
        ("classifier", RandomForestClassifier(
            n_estimators=350,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1
        ))
    ])

df = pd.read_csv(DATA_PATH)

X = df.drop("label", axis=1)
y = df["label"]

# Train initial model to find important features
ranking_model = make_model(list(X.columns))
ranking_model.fit(X, y)

importance = ranking_model.named_steps[
    "classifier"
].feature_importances_

ranked = sorted(
    zip(X.columns, importance),
    key=lambda x: x[1],
    reverse=True
)

features = [name for name, score in ranked[:6]]

print("Selected features:", features)

# Train final model
model = make_model(features)
model.fit(X[features], y)

joblib.dump({
    "pipeline": model,
    "features": features,
    "target": "label"
}, "model.joblib")

print("Model trained and saved successfully!")
