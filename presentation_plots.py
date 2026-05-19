"""
presentation_plots.py

Generates 10 PNGs for a presentation on predicting player affective states
from gameplay telemetry. Reads dataset.csv and model_comparison_results.csv
from the current directory, writes all images to presentation_plots/.

If shap is missing, install with:
    conda install -c conda-forge shap -y
"""

# ---------------------------------------------------------------------------
# 0. Imports & setup
# ---------------------------------------------------------------------------
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")  # never open windows; save to files
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

import xgboost as xgb
import lightgbm as lgb

try:
    import shap
except ImportError:
    print("ERROR: shap is not installed. Run:")
    print("  conda install -c conda-forge shap -y")
    sys.exit(1)


RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# Visual style
sns.set_style("whitegrid")
PALETTE = "Set2"
TITLE_SIZE = 16
LABEL_SIZE = 13
TICK_SIZE = 11

PLOT_DIR = "presentation_plots"
os.makedirs(PLOT_DIR, exist_ok=True)

NUMERIC_FEATURES = [
    "shots_fired", "shots_hit", "accuracy", "click_freq",
    "avg_mouse_speed", "mouse_var", "aim_error",
    "movement_presses", "direction_changes", "distance_moved",
    "idle_ratio", "proximity_time", "damage_taken", "damage_dealt",
    "player_health", "low_health_time", "survival_time", "aggression_index",
]


# ---------------------------------------------------------------------------
# 1. Load data and build feature matrix
# ---------------------------------------------------------------------------
df = pd.read_csv("dataset.csv")
df = df.dropna(subset=["emotion"])
df = df[df["emotion"].astype(str).str.strip() != ""]

assert 'Anxious' not in df['emotion'].unique(), \
    "Anxious labels still present — check dataset"
print("Classes found:", df['emotion'].value_counts().to_dict())

# Behavioral telemetry only — no difficulty features.
X = df[NUMERIC_FEATURES].reset_index(drop=True)
y = df["emotion"].astype(str).reset_index(drop=True)
class_labels = sorted(y.unique().tolist())

print(f"Loaded {len(X)} samples, {X.shape[1]} features, "
      f"{len(class_labels)} classes: {class_labels}")


# ---------------------------------------------------------------------------
# 2. Load comparison results
# ---------------------------------------------------------------------------
results_df = pd.read_csv("model_comparison_results_updated.csv")
results_df = (results_df.sort_values("macro_f1_mean", ascending=False)
                         .reset_index(drop=True))

# Random Forest is the designated model for the confusion matrix,
# feature importance and SHAP plots.
best_model_name = "RandomForest"
print(f"Designated model for confusion matrix / importance / SHAP: {best_model_name}")


# ---------------------------------------------------------------------------
# 3. Model factories — match the hyperparameters in model_comparison.py
# ---------------------------------------------------------------------------
NEEDS_ENCODING = {"XGBoost"}  # XGB wants integer labels
label_encoder = LabelEncoder().fit(y)
y_encoded = label_encoder.transform(y)


def make_model(name):
    if name == "LogisticRegression":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_SEED)),
        ])
    if name == "RandomForest":
        return RandomForestClassifier(
            n_estimators=300, class_weight="balanced",
            random_state=RANDOM_SEED, n_jobs=-1,
        )
    if name == "XGBoost":
        return xgb.XGBClassifier(
            objective="multi:softprob", n_estimators=300, max_depth=6,
            learning_rate=0.1, eval_metric="mlogloss",
            random_state=RANDOM_SEED, n_jobs=-1, verbosity=0,
        )
    if name == "LightGBM":
        return lgb.LGBMClassifier(
            objective="multiclass", n_estimators=300, max_depth=6,
            learning_rate=0.1, random_state=RANDOM_SEED,
            n_jobs=-1, verbosity=-1,
        )
    if name == "SVM_RBF":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", class_weight="balanced",
                        random_state=RANDOM_SEED)),
        ])
    raise ValueError(f"Unknown model: {name}")


cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)


# ---------------------------------------------------------------------------
# 4. Train Random Forest on full data (used by plots 6, 7, 8, 9)
# ---------------------------------------------------------------------------
print("Training Random Forest on the full dataset for SHAP / importance...")
le = LabelEncoder()
y_encoded_full = le.fit_transform(y)
best_model = RandomForestClassifier(
    n_estimators=300, class_weight="balanced", random_state=RANDOM_SEED,
)
best_model.fit(X, y_encoded_full)


# ---------------------------------------------------------------------------
# 5. Per-emotion color map (consistent across plots)
# ---------------------------------------------------------------------------
emotion_palette = sns.color_palette(PALETTE, n_colors=len(class_labels))
emotion_colors = dict(zip(class_labels, emotion_palette))


# ===========================================================================
# Plot 1 — Class Distribution
# ===========================================================================
print("Generating plot 1/10: class distribution...")
counts = y.value_counts().sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.bar(
    counts.index, counts.values,
    color=[emotion_colors[e] for e in counts.index],
)
for bar, v in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + counts.max() * 0.005,
            f"{int(v)}", ha="center", va="bottom", fontsize=TICK_SIZE)
ax.set_title("Emotion Class Distribution", fontsize=TITLE_SIZE)
ax.set_xlabel("Emotion", fontsize=LABEL_SIZE)
ax.set_ylabel("Number of Samples", fontsize=LABEL_SIZE)
ax.tick_params(labelsize=TICK_SIZE)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "01_class_distribution.png"), dpi=120)
plt.close(fig)


# ===========================================================================
# Plot 2 — Feature Correlation Heatmap (18 behavioral features only)
# ===========================================================================
print("Generating plot 2/10: feature correlation heatmap...")
corr = X[NUMERIC_FEATURES].corr()
fig, ax = plt.subplots(figsize=(14, 12))
sns.heatmap(
    corr, cmap="coolwarm", center=0, vmin=-1, vmax=1,
    annot=True, fmt=".2f", square=True, ax=ax,
    cbar_kws={"shrink": 0.8},
    annot_kws={"size": 9},
)
ax.set_title("Feature Correlation Matrix", fontsize=TITLE_SIZE, pad=14)
plt.xticks(rotation=45, ha="right", fontsize=TICK_SIZE)
plt.yticks(rotation=0, fontsize=TICK_SIZE)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "02_feature_correlation.png"), dpi=120)
plt.close(fig)


# ===========================================================================
# Plot 3 — Model Comparison Grouped Bar Chart
# ===========================================================================
print("Generating plot 3/10: model comparison...")
sorted_df = results_df.sort_values("macro_f1_mean", ascending=False).reset_index(drop=True)
xpos = np.arange(len(sorted_df))
bar_w = 0.38
two_color = sns.color_palette(PALETTE, n_colors=2)

fig, ax = plt.subplots(figsize=(11, 6))
b1 = ax.bar(xpos - bar_w / 2, sorted_df["accuracy_mean"], bar_w,
            label="Accuracy", color=two_color[0])
b2 = ax.bar(xpos + bar_w / 2, sorted_df["macro_f1_mean"], bar_w,
            label="Macro-F1", color=two_color[1])
for bars in (b1, b2):
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{bar.get_height():.2f}",
                ha="center", va="bottom", fontsize=10)
ax.set_xticks(xpos)
ax.set_xticklabels(sorted_df["model"], rotation=15, ha="right", fontsize=TICK_SIZE)
ax.set_title("Model Comparison: Accuracy vs Macro-F1", fontsize=TITLE_SIZE)
ax.set_ylabel("Score", fontsize=LABEL_SIZE)
ax.set_ylim(0, max(sorted_df["accuracy_mean"].max(),
                   sorted_df["macro_f1_mean"].max()) * 1.18)
ax.legend(fontsize=TICK_SIZE)
ax.tick_params(labelsize=TICK_SIZE)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "03_model_comparison.png"), dpi=120)
plt.close(fig)


# ===========================================================================
# Plot 4 — Per-Class F1 by Model
# Computes per-class F1 by running cross_val_predict for each model.
# Also stores OOF predictions and per-model fit time for reuse by plots 5/10.
# ===========================================================================
print("Generating plot 4/10: per-class F1 by model "
      "(running cross_val_predict for every model — takes a minute)...")

perclass_data = {}
oof_predictions = {}
training_times = {}

for name in sorted_df["model"]:
    fit_y = y_encoded if name in NEEDS_ENCODING else y

    # OOF predictions via 5-fold CV
    model_cv = make_model(name)
    y_pred = cross_val_predict(model_cv, X, fit_y, cv=cv, n_jobs=-1)
    if name in NEEDS_ENCODING:
        y_pred = label_encoder.inverse_transform(y_pred)
    oof_predictions[name] = y_pred
    perclass_data[name] = f1_score(
        y, y_pred, labels=class_labels, average=None, zero_division=0,
    )

    # Single full-data fit for the training-time metric (Plot 10)
    model_full = make_model(name)
    t0 = time.time()
    model_full.fit(X, fit_y)
    training_times[name] = time.time() - t0

perclass_df = pd.DataFrame(perclass_data, index=class_labels)

n_models = len(perclass_df.columns)
n_classes = len(class_labels)
bar_w = 0.8 / n_models
xpos = np.arange(n_classes)
model_palette = sns.color_palette(PALETTE, n_colors=n_models)

fig, ax = plt.subplots(figsize=(12, 6))
for i, model_name in enumerate(perclass_df.columns):
    offset = (i - n_models / 2) * bar_w + bar_w / 2
    ax.bar(xpos + offset, perclass_df[model_name].values, bar_w,
           label=model_name, color=model_palette[i])
ax.set_xticks(xpos)
ax.set_xticklabels(class_labels, fontsize=TICK_SIZE)
ax.set_title("Per-Class F1 Score by Model", fontsize=TITLE_SIZE)
ax.set_xlabel("Emotion class", fontsize=LABEL_SIZE)
ax.set_ylabel("F1 Score", fontsize=LABEL_SIZE)
ax.set_ylim(0, max(perclass_df.values.max() * 1.15, 0.9))
ax.legend(fontsize=TICK_SIZE - 1, loc="upper right")
ax.tick_params(labelsize=TICK_SIZE)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "04_perclass_f1.png"), dpi=120)
plt.close(fig)


# ===========================================================================
# Plot 5 — Confusion Matrix for the Best Model (reuse OOF from Plot 4)
# ===========================================================================
print("Generating plot 5/10: confusion matrix for Random Forest...")
y_pred_best = oof_predictions[best_model_name]
cm = confusion_matrix(y, y_pred_best, labels=class_labels)
cm_prop = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)

fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(
    cm_prop, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1,
    xticklabels=class_labels, yticklabels=class_labels, ax=ax,
    cbar_kws={"label": "proportion of true class"},
    annot_kws={"size": 12},
)
ax.set_title("Confusion Matrix — Random Forest", fontsize=TITLE_SIZE)
ax.set_xlabel("Predicted emotion", fontsize=LABEL_SIZE)
ax.set_ylabel("True emotion", fontsize=LABEL_SIZE)
ax.tick_params(labelsize=TICK_SIZE)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "05_confusion_matrix.png"), dpi=120)
plt.close(fig)


# ===========================================================================
# Plot 6 — Feature Importance Bar Chart (best tree model, full-data fit)
# ===========================================================================
print("Generating plot 6/10: feature importance for Random Forest...")
importances = pd.Series(best_model.feature_importances_, index=X.columns)
top10 = importances.sort_values(ascending=False).head(10)
top10_for_plot = top10[::-1]  # reverse so highest sits at top of horizontal bars

fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.barh(
    top10_for_plot.index, top10_for_plot.values,
    color=sns.color_palette(PALETTE, n_colors=10),
)
for bar, v in zip(bars, top10_for_plot.values):
    ax.text(v + top10.max() * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.3f}", va="center", fontsize=TICK_SIZE)
ax.set_title("Top 10 Feature Importances — Random Forest",
             fontsize=TITLE_SIZE)
ax.set_xlabel("Importance Score", fontsize=LABEL_SIZE)
ax.set_ylabel("Feature Name", fontsize=LABEL_SIZE)
ax.set_xlim(0, top10.max() * 1.18)
ax.tick_params(labelsize=TICK_SIZE)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "06_feature_importance.png"), dpi=120)
plt.close(fig)


# ===========================================================================
# SHAP — compute values once, reuse for plots 7, 8, 9
# ===========================================================================
print("Computing SHAP values (this can take a minute)...")
explainer = shap.TreeExplainer(best_model)
shap_raw = explainer.shap_values(X)

# Normalize SHAP output across SHAP versions / model types to a list of (n, f)
if isinstance(shap_raw, list):
    shap_list = shap_raw
elif hasattr(shap_raw, "ndim") and shap_raw.ndim == 3:
    # (n_samples, n_features, n_classes) -> list of (n_samples, n_features)
    shap_list = [shap_raw[:, :, i] for i in range(shap_raw.shape[2])]
else:
    shap_list = [shap_raw]

# Mean |SHAP| per feature, averaged across classes — used for ranking + Plot 9
mean_abs_per_class = np.stack([np.abs(sv).mean(axis=0) for sv in shap_list])
mean_abs_shap = mean_abs_per_class.mean(axis=0)
shap_importance = pd.Series(mean_abs_shap, index=X.columns).sort_values(ascending=False)

# Class names for SHAP legend — best_model was trained on label-encoded y
shap_class_names = le.classes_.tolist()


# ===========================================================================
# Plot 7 — SHAP Beeswarm Summary
# For multiclass the classic shap.summary_plot with plot_type="dot" needs a
# 2D array, so we collapse per-class SHAP magnitudes to one number per
# (sample, feature) before plotting.
# ===========================================================================
print("Generating plot 7/10: SHAP beeswarm summary...")
if len(shap_list) > 1:
    shap_for_beeswarm = np.mean(np.abs(np.stack(shap_list)), axis=0)
else:
    shap_for_beeswarm = shap_list[0]

plt.figure(figsize=(11, 8))
shap.summary_plot(
    shap_for_beeswarm, X,
    feature_names=X.columns.tolist(),
    max_display=15, show=False, plot_type="dot",
)
plt.suptitle("SHAP Summary Plot (Beeswarm)", fontsize=TITLE_SIZE, y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "07_shap_summary_beeswarm.png"),
            dpi=120, bbox_inches="tight")
plt.close("all")


# ===========================================================================
# Plot 8 — SHAP Bar (mean |SHAP|, stacked per class for multiclass)
# ===========================================================================
print("Generating plot 8/10: SHAP bar plot...")
plt.figure(figsize=(11, 8))
if len(shap_list) > 1:
    shap.summary_plot(
        shap_list, X,
        feature_names=X.columns.tolist(),
        class_names=shap_class_names,
        max_display=15, show=False, plot_type="bar",
    )
else:
    shap.summary_plot(
        shap_list[0], X,
        feature_names=X.columns.tolist(),
        max_display=15, show=False, plot_type="bar",
    )
plt.suptitle("SHAP Feature Importance (Mean Absolute Value)",
             fontsize=TITLE_SIZE, y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "08_shap_bar.png"),
            dpi=120, bbox_inches="tight")
plt.close("all")


# ===========================================================================
# Plot 9 — Top-4 SHAP features: distribution per emotion (2x2 box plots)
# ===========================================================================
print("Generating plot 9/10: top-feature box plots by emotion...")
top4_features = shap_importance.head(4).index.tolist()

fig, axes = plt.subplots(2, 2, figsize=(13, 10))
for ax, feat in zip(axes.flatten(), top4_features):
    plot_df = pd.DataFrame({"value": X[feat].values, "emotion": y.values})
    sns.boxplot(
        data=plot_df, x="emotion", y="value", ax=ax,
        order=class_labels, palette=PALETTE,
    )
    ax.set_title(feat, fontsize=TITLE_SIZE - 2)
    ax.set_xlabel("Emotion class", fontsize=LABEL_SIZE)
    ax.set_ylabel("Feature value", fontsize=LABEL_SIZE)
    ax.tick_params(labelsize=TICK_SIZE)
fig.suptitle("Top Feature Distributions by Emotion Class",
             fontsize=TITLE_SIZE, y=1.00)
plt.tight_layout(rect=(0, 0, 1, 0.97))
plt.savefig(os.path.join(PLOT_DIR, "09_feature_boxplots.png"), dpi=120)
plt.close(fig)


# ===========================================================================
# Plot 10 — Macro-F1 vs Training Time (scatter, one point per model)
# ===========================================================================
print("Generating plot 10/10: macro-F1 vs training time...")
fig, ax = plt.subplots(figsize=(11, 7))
scatter_palette = sns.color_palette(PALETTE, n_colors=len(sorted_df))

for i, (_, row) in enumerate(sorted_df.iterrows()):
    name = row["model"]
    t = training_times[name]
    f1 = row["macro_f1_mean"]
    ax.scatter(t, f1, s=150, color=scatter_palette[i], label=name,
               edgecolor="black", linewidth=0.6, zorder=3)
    ax.annotate(name, (t, f1), xytext=(9, 6), textcoords="offset points",
                fontsize=TICK_SIZE)

# Baseline reference line at Logistic Regression's macro-F1
if "LogisticRegression" in sorted_df["model"].values:
    lr_f1 = float(sorted_df.loc[sorted_df["model"] == "LogisticRegression",
                                "macro_f1_mean"].iloc[0])
    ax.axhline(lr_f1, linestyle="--", color="gray", linewidth=1.2,
               label=f"LogReg baseline ({lr_f1:.3f})")

ax.set_title("Model Efficiency: Macro-F1 vs Training Time",
             fontsize=TITLE_SIZE)
ax.set_xlabel("Training Time (seconds)", fontsize=LABEL_SIZE)
ax.set_ylabel("Macro-F1 Score", fontsize=LABEL_SIZE)
ax.tick_params(labelsize=TICK_SIZE)
ax.legend(fontsize=TICK_SIZE - 1, loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "10_accuracy_vs_time.png"), dpi=120)
plt.close(fig)


# ---------------------------------------------------------------------------
# Final report
# ---------------------------------------------------------------------------
print()
print(f"All 10 plots saved to {PLOT_DIR}/")
print()
expected = [
    "01_class_distribution.png",
    "02_feature_correlation.png",
    "03_model_comparison.png",
    "04_perclass_f1.png",
    "05_confusion_matrix.png",
    "06_feature_importance.png",
    "07_shap_summary_beeswarm.png",
    "08_shap_bar.png",
    "09_feature_boxplots.png",
    "10_accuracy_vs_time.png",
]
for fname in expected:
    path = os.path.join(PLOT_DIR, fname)
    status = "OK     " if os.path.isfile(path) else "MISSING"
    print(f"  [{status}] {fname}")
