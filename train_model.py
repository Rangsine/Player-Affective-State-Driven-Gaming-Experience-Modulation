"""
train_model.py

Trains a Random Forest affect classifier on the full dataset.csv and saves
three artifacts for the adaptive game (MLPR_GAME_v3.py) to load at runtime:
    affect_model.pkl     — the fitted RandomForestClassifier
    label_encoder.pkl    — the fitted LabelEncoder for the emotion target
    feature_columns.pkl  — the exact ordered list of feature column names

No train/test split is performed — this is a deployment artifact, so we
train on every available row.
"""

import os
import sys
import warnings

warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder


RANDOM_SEED = 42
DATA_PATH = "dataset.csv"

NUMERIC_FEATURES = [
    "shots_fired", "shots_hit", "accuracy", "click_freq",
    "avg_mouse_speed", "mouse_var", "aim_error",
    "movement_presses", "direction_changes", "distance_moved",
    "idle_ratio", "proximity_time", "damage_taken", "damage_dealt",
    "player_health", "low_health_time", "survival_time", "aggression_index",
]


# ---------- LOAD DATA ----------
if not os.path.isfile(DATA_PATH):
    print(f"ERROR: {DATA_PATH} not found in current directory.")
    sys.exit(1)

df = pd.read_csv(DATA_PATH)
df = df.dropna(subset=["emotion"])
df = df[df["emotion"].astype(str).str.strip() != ""]

assert 'Anxious' not in df['emotion'].unique(), \
    "Anxious labels still present in dataset — check your CSV"
print("Classes found in dataset:")
print(df['emotion'].value_counts())

print(f"Loaded {len(df)} labelled samples from {DATA_PATH}")


# ---------- BUILD FEATURE MATRIX ----------
# Behavioral telemetry only — difficulty is no longer a feature.
feature_columns = list(NUMERIC_FEATURES)
X = df[feature_columns].reset_index(drop=True)


# ---------- ENCODE TARGET ----------
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(df["emotion"].astype(str))


# ---------- TRAIN MODEL ----------
print("Training Random Forest (n_estimators=300, class_weight='balanced')...")
model = RandomForestClassifier(
    n_estimators=300,
    class_weight="balanced",
    random_state=RANDOM_SEED,
    n_jobs=-1,
)
model.fit(X, y)


# ---------- PERSIST ARTIFACTS ----------
joblib.dump(model, "affect_model.pkl")
joblib.dump(label_encoder, "label_encoder.pkl")
joblib.dump(feature_columns, "feature_columns.pkl")


# ---------- CONFIRMATION ----------
print()
print("Random Forest model saved   -> affect_model.pkl")
print("Label encoder saved         -> label_encoder.pkl")
print("Feature columns saved       -> feature_columns.pkl")
print()
print(f"Classes (in label-encoded order): {list(label_encoder.classes_)}")
print()
print(f"Feature columns ({len(feature_columns)} total, in order):")
for i, col in enumerate(feature_columns):
    print(f"  {i:2d}. {col}")
