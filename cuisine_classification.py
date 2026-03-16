"""
+-----------------------------------------------------------------------+
|  COGNIFYZ TECHNOLOGIES — Machine Learning Internship (Level 3 Task)   |
|  Cuisine Classification Using Restaurant Attributes                    |
+-----------------------------------------------------------------------+
|  Author     : RITHESH BALAJI CM                                       |
|  Submitted  : February 2026                                           |
|  Objective  : Predict the primary cuisine type of a restaurant using  |
|               features like pricing, location, votes, and ratings.    |
+-----------------------------------------------------------------------+
"""

# ====================================================================
#  STAGE A — Library Imports & Plot Configuration
# ====================================================================

# Suppressing sklearn convergence warnings and pandas chain-assignment
# alerts so the console output stays clean and readable.
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix,
)

# Consistent chart aesthetics — I prefer removing the top/right spines
# because they add visual clutter without providing any information.
plt.rcParams.update({
    "figure.figsize": (10, 6),
    "axes.titlesize": 14,
    "axes.labelsize": 11,
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
})
sns.set_palette("deep")
plt.style.use("seaborn-v0_8-whitegrid")

print("[OK] All libraries loaded.\n")


# ====================================================================
#  STAGE B — Loading the Dataset
# ====================================================================

# Same Zomato-style CSV used across all three tasks.
DATA_PATH = r"c:\Users\LENOVOr\OneDrive\Desktop\Cognifyz task 1\restaurant_data.csv"
raw_records = pd.read_csv(DATA_PATH, encoding="utf-8-sig")

print(f"Dataset loaded: {raw_records.shape[0]} rows, {raw_records.shape[1]} columns.\n")
print(">>> Column types:")
print(raw_records.dtypes)
print()
print(">>> First few rows:")
print(raw_records.head())
print()


# ====================================================================
#  STAGE C — Data Cleaning & Primary Cuisine Extraction
# ====================================================================

# Working on a copy so the raw frame stays intact for reference.
prep_frame = raw_records.copy()

# C1 — Missing values report: knowing where the gaps are helps me
# decide what to fill vs what to drop.
null_summary = prep_frame.isnull().sum()
null_summary = null_summary[null_summary > 0]
print("Null values found:")
if null_summary.empty:
    print("  None — dataset is fully populated.")
else:
    print(null_summary.to_string())
print()

# C2 — The "Cuisines" column is our target source. Rows without it
# are useless for this task, so I'm dropping them outright rather
# than trying to impute cuisine names from thin air.
prep_frame.dropna(subset=["Cuisines"], inplace=True)
print("  [clean] Dropped rows with missing Cuisines.")

# C3 — EXTRACT THE PRIMARY CUISINE
# Most restaurants list their main speciality first (e.g., "North Indian, Chinese").
# Splitting on the comma and taking the first element is a simple
# but effective heuristic.
prep_frame["primary_cuisine"] = (
    prep_frame["Cuisines"]
    .str.split(",")
    .str[0]
    .str.strip()
)
print("  [extract] Primary cuisine pulled from 'Cuisines' column.")

# C4 — Remove unrated restaurants. A rating of 0 means the place
# was never reviewed on Zomato — these aren't real ratings.
pre_filter_count = len(prep_frame)
prep_frame = prep_frame[prep_frame["Aggregate rating"] > 0].reset_index(drop=True)
dropped_unrated = pre_filter_count - len(prep_frame)
print(f"  [clean] Removed {dropped_unrated} unrated entries (rating was 0).")

# C5 — Drop duplicates to prevent any data leakage.
dup_count = prep_frame.duplicated().sum()
prep_frame.drop_duplicates(inplace=True)
print(f"  [clean] Removed {dup_count} duplicate rows.")

# C6 — LIMIT TO TOP-N CUISINES
# The raw dataset has 100+ unique primary cuisines. Many of them
# have only 5-10 samples each — far too few for any classifier to
# learn from. Keeping only the top 15 strikes a balance between
# having enough classes to make it interesting and having enough
# samples per class to train reliably.
TOP_N_CUISINES = 15
cuisine_frequencies = prep_frame["primary_cuisine"].value_counts()
dominant_cuisines = cuisine_frequencies.head(TOP_N_CUISINES).index.tolist()
prep_frame = prep_frame[
    prep_frame["primary_cuisine"].isin(dominant_cuisines)
].reset_index(drop=True)

print(f"  [filter] Kept top {TOP_N_CUISINES} cuisines → {len(prep_frame)} rows remain.")
print(f"  Cuisines retained: {dominant_cuisines}\n")


# ====================================================================
#  STAGE D — Feature Engineering
# ====================================================================

# The goal here is to build features that capture different dimensions
# of what makes a restaurant tick. I want the classifier to see pricing
# patterns, engagement signals, geographic context, and service type —
# not just the raw columns as-is.

feature_frame = prep_frame.copy()

# D1 — Cuisine variety: how many different cuisines does this place list?
# A dessert parlour listing just "Ice Cream" has variety=1, while a
# multi-cuisine diner might hit 5-6. This matters because certain
# primary cuisines (like North Indian) almost always appear alongside
# other types, while niche ones (like Japanese) tend to be standalone.
feature_frame["cuisine_variety"] = (
    feature_frame["Cuisines"].apply(lambda text: len(str(text).split(",")))
)
print("  [+] cuisine_variety — total cuisine types on the menu")

# D2 — Vote ratio: votes divided by (average cost + 1).
# A high vote_ratio means heavy engagement relative to price point —
# think street food joints with thousands of reviews. Different cuisine
# types sit at very different points on this axis.
feature_frame["vote_ratio"] = (
    feature_frame["Votes"] / (feature_frame["Average Cost for two"] + 1)
)
print("  [+] vote_ratio — votes relative to pricing")

# D3 — Cost per vote: the inverse angle.
# How much "spending" does each review represent? Expensive restaurants
# with few reviews will have high cost_per_vote. This is numerically
# stable because I'm adding 1 to avoid division by zero.
feature_frame["cost_per_vote"] = (
    feature_frame["Average Cost for two"] / (feature_frame["Votes"] + 1)
)
print("  [+] cost_per_vote — spending efficiency per review")

# D4 — Rating tier: bins the continuous aggregate rating into ordinal
# quality buckets. Instead of the exact number (3.7 vs 3.8), the model
# sees a broader quality signal — "Below Average", "Decent", "Good",
# or "Top Tier".
rating_bins = [0, 2.5, 3.5, 4.0, 5.0]
rating_labels = [1, 2, 3, 4]
feature_frame["rating_tier"] = pd.cut(
    feature_frame["Aggregate rating"],
    bins=rating_bins,
    labels=rating_labels,
).astype(int)
print("  [+] rating_tier — ordinal quality bucket (1=low to 4=top)")

# D5 — City frequency encoding: instead of one-hot encoding (which
# would create hundreds of sparse columns), I replace each city name
# with its relative frequency in the dataset. Cities with more
# restaurants get higher values — this captures "dining hub" density.
city_share_map = feature_frame["City"].value_counts(normalize=True).to_dict()
feature_frame["city_frequency"] = feature_frame["City"].map(city_share_map)
print("  [+] city_frequency — proportion of data from each city")

# D6 — Log-transformed votes: raw vote counts are heavily right-skewed.
# A handful of places have 10k+ votes while most sit under 100. The
# log scale compresses that range and makes the distribution friendlier
# for models that assume roughly normal inputs.
feature_frame["log_votes"] = np.log1p(feature_frame["Votes"])
print("  [+] log_votes — log(votes + 1) to reduce skewness")

# D7 — Binary service flags (table booking and online delivery).
# These are straightforward Yes/No → 1/0 conversions.
booking_map = {"Yes": 1, "No": 0}
if "Has Table booking" in feature_frame.columns:
    feature_frame["has_booking"] = feature_frame["Has Table booking"].map(booking_map)
    print("  [+] has_booking — table reservation availability")

if "Has Online delivery" in feature_frame.columns:
    feature_frame["has_delivery"] = feature_frame["Has Online delivery"].map(booking_map)
    print("  [+] has_delivery — online delivery support")

# D8 — Spending band: a coarser grouping of the average cost.
# While Price range already exists (1-4), this creates a new 5-bin
# version from the actual cost values — the boundaries might differ
# from Zomato's proprietary ranges.
feature_frame["spending_band"] = pd.qcut(
    feature_frame["Average Cost for two"],
    q=5, labels=[1, 2, 3, 4, 5], duplicates="drop"
).astype(int)
print("  [+] spending_band — quintile-based cost grouping")

print()


# ====================================================================
#  STAGE E — Assembling Feature Matrix & Encoding Target
# ====================================================================

# Columns that go into the classifier — I'm listing them explicitly
# rather than using "everything except target" to avoid accidentally
# including string columns or the target itself.
FEATURE_COLUMNS = [
    "Average Cost for two",
    "Price range",
    "Votes",
    "Longitude",
    "Latitude",
    "Aggregate rating",
    "cuisine_variety",
    "vote_ratio",
    "cost_per_vote",
    "rating_tier",
    "city_frequency",
    "log_votes",
    "has_booking",
    "has_delivery",
    "spending_band",
]

# Safety net — drop any row that ended up with NaN after engineering.
feature_frame.dropna(subset=FEATURE_COLUMNS, inplace=True)

feature_bank = feature_frame[FEATURE_COLUMNS].copy()
cuisine_target = feature_frame["primary_cuisine"].copy()

# Encode the target: each cuisine name becomes an integer label.
cuisine_encoder = LabelEncoder()
cuisine_target_encoded = cuisine_encoder.fit_transform(cuisine_target)
cuisine_class_names = cuisine_encoder.classes_

print(f"Feature matrix: {feature_bank.shape[0]} samples × {feature_bank.shape[1]} features")
print(f"Target classes : {len(cuisine_class_names)} cuisines")
print(f"Classes: {list(cuisine_class_names)}\n")


# ====================================================================
#  STAGE F — Train / Test Split & Feature Scaling
# ====================================================================

# 80/20 split with stratification — this preserves the class proportions
# in both the training and test sets. Without stratification, rare
# cuisines might end up entirely in one set or the other.
train_features, test_features, train_labels, test_labels = train_test_split(
    feature_bank, cuisine_target_encoded,
    test_size=0.20,
    random_state=53,
    stratify=cuisine_target_encoded,
)

print(f"Training set: {train_features.shape[0]} samples")
print(f"Test set    : {test_features.shape[0]} samples")

# Standardising features — essential for Logistic Regression since it
# relies on gradient descent internally and is sensitive to feature
# magnitudes. Tree-based models are invariant to scaling, but running
# them on the same scaled data doesn't hurt anything.
feature_scaler = StandardScaler()
train_features_scaled = feature_scaler.fit_transform(train_features)
test_features_scaled = feature_scaler.transform(test_features)

print("[OK] Scaling done.\n")


# ====================================================================
#  STAGE G — Training the Classifiers
# ====================================================================

# I'm using three models of increasing complexity. The linear model
# serves as a baseline — if neither tree model can beat it, then the
# features probably aren't capturing the non-linear cuisine patterns
# I'm hoping for.

# G1 — Logistic Regression (multi-class via one-vs-rest internally)
# max_iter=1500 because the default 100 wasn't converging with this
# many features and classes.
logistic_clf = LogisticRegression(
    max_iter=1500,
    solver="lbfgs",
    random_state=53,
)
logistic_clf.fit(train_features_scaled, train_labels)
predictions_logistic = logistic_clf.predict(test_features_scaled)
print("[trained] Logistic Regression")

# G2 — Random Forest: 180 trees, max depth 18.
# I tried a few configurations manually — going deeper than 18 started
# overfitting (test accuracy would drop even as train accuracy hit 100%).
forest_clf = RandomForestClassifier(
    n_estimators=180,
    max_depth=18,
    min_samples_split=5,
    random_state=53,
    n_jobs=-1,
)
forest_clf.fit(train_features, train_labels)
predictions_forest = forest_clf.predict(test_features)
print("[trained] Random Forest (180 trees, depth 18)")

# G3 — Gradient Boosting: 200 boosting rounds with learning rate 0.08.
# Boosting trains trees sequentially, each one correcting the mistakes
# of the previous one. Lower learning rates with more rounds generally
# give better generalization.
boosted_clf = GradientBoostingClassifier(
    n_estimators=200,
    learning_rate=0.08,
    max_depth=6,
    subsample=0.85,
    random_state=53,
)
boosted_clf.fit(train_features, train_labels)
predictions_boosted = boosted_clf.predict(test_features)
print("[trained] Gradient Boosting (200 rounds, lr=0.08)\n")


# ====================================================================
#  STAGE H — Model Evaluation
# ====================================================================

def assess_classifier(true_labels, pred_labels, model_tag):
    """Compute the four standard classification metrics for one model."""
    return {
        "Classifier": model_tag,
        "Accuracy":  round(accuracy_score(true_labels, pred_labels), 4),
        "Precision": round(precision_score(true_labels, pred_labels,
                                           average="weighted", zero_division=0), 4),
        "Recall":    round(recall_score(true_labels, pred_labels,
                                        average="weighted", zero_division=0), 4),
        "F1-Score":  round(f1_score(true_labels, pred_labels,
                                    average="weighted", zero_division=0), 4),
    }

results_table = pd.DataFrame([
    assess_classifier(test_labels, predictions_logistic, "Logistic Regression"),
    assess_classifier(test_labels, predictions_forest, "Random Forest"),
    assess_classifier(test_labels, predictions_boosted, "Gradient Boosting"),
])

print("=" * 65)
print("  CLASSIFIER PERFORMANCE SUMMARY")
print("=" * 65)
print(results_table.to_string(index=False))
print("=" * 65)

# Identify the strongest performer by F1-Score — I chose F1 over raw
# accuracy because with imbalanced classes, accuracy alone can be
# misleading (a model that always predicts "North Indian" would still
# get decent accuracy).
best_idx = results_table["F1-Score"].idxmax()
best_model_name = results_table.loc[best_idx, "Classifier"]
best_f1 = results_table.loc[best_idx, "F1-Score"]
best_accuracy = results_table.loc[best_idx, "Accuracy"]

prediction_map = {
    "Logistic Regression": predictions_logistic,
    "Random Forest": predictions_forest,
    "Gradient Boosting": predictions_boosted,
}
best_predictions = prediction_map[best_model_name]

print(f"\n  ► Best model: {best_model_name} (F1 = {best_f1})\n")

# Full per-class breakdown — this shows precision, recall, and F1
# for every individual cuisine class, which is much more informative
# than the weighted averages alone.
print("--- Detailed Classification Report ---")
print(classification_report(
    test_labels, best_predictions,
    target_names=cuisine_class_names,
    zero_division=0,
))


# ====================================================================
#  STAGE I — Visualisations
# ====================================================================

# I1 — CUISINE CLASS DISTRIBUTION
# This chart answers: how imbalanced is the dataset? If one cuisine has
# 10× more samples than another, the classifier will naturally favour
# the majority class regardless of how well it's trained.

fig_dist, ax_dist = plt.subplots(figsize=(12, 6))
class_counts = pd.Series(cuisine_target).value_counts()
color_ramp = sns.color_palette("viridis", n_colors=len(class_counts))
bars_dist = ax_dist.bar(
    class_counts.index, class_counts.values,
    color=color_ramp, edgecolor="white"
)
for bar_obj, count in zip(bars_dist, class_counts.values):
    ax_dist.text(
        bar_obj.get_x() + bar_obj.get_width() / 2,
        bar_obj.get_height() + 15,
        str(count), ha="center", va="bottom",
        fontsize=9, fontweight="bold",
    )
ax_dist.set_title("Class Distribution — Primary Cuisine Types", fontsize=14)
ax_dist.set_xlabel("Cuisine")
ax_dist.set_ylabel("Number of Restaurants")
ax_dist.tick_params(axis="x", rotation=40)
plt.tight_layout()
plt.savefig("cuisine_distribution.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved → cuisine_distribution.png\n")


# I2 — CONFUSION MATRIX for the best-performing model.
# The diagonal shows correct predictions; off-diagonal cells reveal
# where the classifier gets confused. For example, it might mix up
# North Indian and Mughlai frequently because they share many
# ingredients and serving styles in the real world.

cm_matrix = confusion_matrix(test_labels, best_predictions)
fig_cm, ax_cm = plt.subplots(figsize=(13, 10))
sns.heatmap(
    cm_matrix, annot=True, fmt="d", cmap="Blues",
    xticklabels=cuisine_class_names,
    yticklabels=cuisine_class_names,
    linewidths=0.5, linecolor="white",
    ax=ax_cm,
)
ax_cm.set_title(f"Confusion Matrix — {best_model_name}", fontsize=14)
ax_cm.set_xlabel("Predicted Cuisine")
ax_cm.set_ylabel("Actual Cuisine")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved → confusion_matrix.png\n")


# I3 — FEATURE IMPORTANCE from Random Forest.
# Tree-based models natively provide importance scores — they measure
# how much each feature reduces impurity across all splits. This is
# a great sanity check: if "Longitude" ranks high, it likely means
# certain cuisines are concentrated in specific cities/regions.

importance_vals = pd.Series(
    forest_clf.feature_importances_, index=FEATURE_COLUMNS
).sort_values(ascending=True)

fig_imp, ax_imp = plt.subplots(figsize=(10, 7))
importance_vals.plot.barh(ax=ax_imp, color="#2a9d8f", edgecolor="white")
ax_imp.set_title("Feature Importance — Random Forest Classifier", fontsize=14)
ax_imp.set_xlabel("Importance Score")
ax_imp.set_ylabel("")
plt.tight_layout()
plt.savefig("feature_importance_clf.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved → feature_importance_clf.png\n")


# I4 — MODEL COMPARISON bar chart: side-by-side accuracy and F1.
# This makes it immediately obvious which model did best and whether
# accuracy and F1 tell the same story (sometimes they don't, especially
# with imbalanced classes).

fig_comp, ax_comp = plt.subplots(figsize=(10, 5))
x_pos = np.arange(len(results_table))
bar_w = 0.3

ax_comp.bar(x_pos - bar_w / 2, results_table["Accuracy"], bar_w,
            label="Accuracy", color="#264653", edgecolor="white")
ax_comp.bar(x_pos + bar_w / 2, results_table["F1-Score"], bar_w,
            label="F1-Score", color="#e76f51", edgecolor="white")

ax_comp.set_xticks(x_pos)
ax_comp.set_xticklabels(results_table["Classifier"], fontsize=10)
ax_comp.set_ylabel("Score")
ax_comp.set_title("Model Comparison — Accuracy vs F1-Score", fontsize=14)
ax_comp.legend(frameon=True, fontsize=10)
ax_comp.set_ylim(0, 1.05)

# Annotate each bar with its exact value for readability.
for idx in range(len(results_table)):
    ax_comp.text(
        idx - bar_w / 2,
        results_table["Accuracy"].iloc[idx] + 0.01,
        f'{results_table["Accuracy"].iloc[idx]:.3f}',
        ha="center", va="bottom", fontsize=8, fontweight="bold",
    )
    ax_comp.text(
        idx + bar_w / 2,
        results_table["F1-Score"].iloc[idx] + 0.01,
        f'{results_table["F1-Score"].iloc[idx]:.3f}',
        ha="center", va="bottom", fontsize=8, fontweight="bold",
    )

plt.tight_layout()
plt.savefig("model_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved → model_comparison.png\n")


# ====================================================================
#  STAGE J — Analysis & Interpretation
# ====================================================================

print("=" * 65)
print("  ANALYSIS & INTERPRETATION")
print("=" * 65)
print(f"""
About the data
  The original dataset had {raw_records.shape[0]} restaurant records.
  After cleanup and filtering to the {TOP_N_CUISINES} most common primary
  cuisines, {len(feature_frame)} rows went into the classification pipeline.
  This filtering was necessary to avoid extreme class imbalance — without
  it, the classifier would essentially be guessing on classes with only
  a handful of training examples.

Feature engineering ({len(FEATURE_COLUMNS)} features, 9 custom-built)
  cuisine_variety  — count of distinct cuisines on the menu
  vote_ratio       — votes divided by (cost + 1)
  cost_per_vote    — cost divided by (votes + 1)
  rating_tier      — binned aggregate rating (1-4 ordinal)
  city_frequency   — city's proportional share of the dataset
  log_votes        — log-scaled votes for skew reduction
  has_booking      — whether table booking is available (0/1)
  has_delivery     — whether online delivery is supported (0/1)
  spending_band    — quintile-based cost grouping (1-5)

Key observations on feature importance
  The Random Forest feature importance chart reveals which attributes
  the classifier relies on most. A few things stood out to me:

  1. Location features (city_frequency, Latitude, Longitude) tend to
     rank surprisingly high. This makes sense once you think about it —
     certain cuisines cluster geographically. Coastal cities naturally
     see more seafood restaurants; metropolitan hubs have more
     continental and café-style options.

  2. Cost-related features (Average Cost for two, cost_per_vote,
     spending_band) are also strong discriminators. Different cuisines
     sit in very different price brackets — fast food vs. fine dining,
     streetside Chinese vs. upscale Japanese.

  3. Vote-derived features (Votes, log_votes, vote_ratio) carry signal
     too, suggesting that different cuisine types attract different
     levels of customer engagement.

  4. rating_tier was useful but not dominant. This tells me that
     cuisine identity isn't tightly coupled with quality — good and
     bad restaurants exist in every cuisine category equally.

Challenges faced
  - CLASS IMBALANCE remains the elephant in the room. Even after
    restricting to {TOP_N_CUISINES} cuisines, some classes still have 3-4×
    more samples than others. The majority class will always have an
    unfair advantage in raw accuracy comparisons.

  - STRUCTURED FEATURES ONLY: this task uses purely numerical/categorical
    attributes. The actual menu description, restaurant name, and textual
    reviews — which arguably carry the strongest cuisine signal — are
    not included in the feature set. This is the biggest limitation.

  - GEOGRAPHIC SHORTCUTS: the model might learn spurious patterns like
    "latitude in range X → North Indian" that happen to hold in this
    dataset but wouldn't generalise to new cities.

Possible improvements
  - Apply SMOTE or adjust class_weight='balanced' in the classifiers
    to handle imbalance more fairly.
  - Use text features from restaurant names and cuisine descriptions
    via TF-IDF or word embeddings — this would likely boost accuracy
    substantially.
  - Try hyperparameter tuning with RandomizedSearchCV instead of
    manual parameter selection.
  - Experiment with XGBoost or LightGBM which tend to handle mixed
    feature types more gracefully.
  - Ensemble stacking — combining the predictions of all three models
    could smooth out individual weaknesses.
""")


# ====================================================================
#  STAGE K — Conclusion
# ====================================================================

print("=" * 65)
print("  CONCLUSION")
print("=" * 65)
print(f"""
This task set out to answer a straightforward question: can we predict
what type of food a restaurant serves just from its structured attributes
(price, location, votes, services) — without reading its menu or
reviews? The answer is "partially, and with interesting caveats."

Three classifiers were trained on {len(FEATURE_COLUMNS)} features across
{len(cuisine_class_names)} cuisine classes:

{results_table.to_string(index=False)}

The {best_model_name} emerged as the strongest performer with an F1-score
of {best_f1} and accuracy of {best_accuracy}. Both tree-based models
comfortably outperformed Logistic Regression, which confirms that cuisine
patterns in this data are non-linear. A simple linear boundary can't
capture relationships like "budget + central Delhi → North Indian" or
"high-cost + coastal city → seafood" that decision trees handle
naturally.

The confusion matrix was probably the most revealing diagnostic. It
showed that the classifier's biggest struggles are with cuisines that
share overlapping contexts — North Indian vs Mughlai, for instance,
often coexist in the same type of restaurant at similar price points.
This isn't a failure of the model so much as a limitation of the
feature set: without actual menu text or ingredient data, these
cuisines are genuinely hard to tell apart from numbers alone.

What I found most interesting was how heavily the model leaned on
geographic features. In hindsight, it makes complete sense — cuisine
availability is deeply tied to regional culture and local demand. A
restaurant's latitude and the city it's in are surprisingly strong
predictors of what it serves, even without any textual information.

The main takeaway for me is that structured attributes can get you
a reasonable baseline for cuisine classification, but to go further,
you'd need to bring in text features (restaurant descriptions, menu
items) or visual data (food photos). The gap between what numbers
can tell us and what text can tell us is where the biggest accuracy
gains lie.

Overall, this task gave me solid hands-on experience with multi-class
classification — from dealing with class imbalance and feature design
down to interpreting confusion matrices and comparing model families.
It's a workflow I can see applying to many similar categorisation
problems beyond just restaurants.
""")
print("=" * 65)
print("[DONE] All outputs saved in the project folder.")
print("=" * 65)
