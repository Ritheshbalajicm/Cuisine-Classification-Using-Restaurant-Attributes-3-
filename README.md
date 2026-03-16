# Cuisine Classification Using Restaurant Attributes

**COGNIFYZ TECHNOLOGIES — Machine Learning Internship (Level 3 Task)**

This project focuses on predicting the primary cuisine type of a restaurant using structured attributes like pricing, location, votes, and ratings. 

## 🎯 Objective
Predict the primary cuisine of a restaurant without relying on textual features like menu descriptions or reviews. This highlights how non-linear relationship patterns (location, cost bracket) can act as strong signals for the type of food served.

## 📊 Dataset
The dataset `restaurant_data.csv` contains multiple columns out of which only structured, tabular attributes are used:
- **Location details** (`Latitude`, `Longitude`, `City`)
- **Cost / Pricing info** (`Average Cost for two`, `Price range`)
- **Popularity metrics** (`Votes`, `Aggregate rating`)
- **Services** (`Has Table booking`, `Has Online delivery`)

*Note: The script isolates the dataset down to the top 15 most frequent primary cuisines to manage extreme class imbalance.*

## ⚙️ Feature Engineering
A total of 15 key features were crafted/transformed prior to modeling:
- **`cuisine_variety`**: Number of distinct cuisines a restaurant offers.
- **`vote_ratio`**: Votes normalized relative to the price.
- **`cost_per_vote`**: Spending efficiency per review.
- **`rating_tier`**: Binned ordinal tier of aggregate rating (1 to 4).
- **`city_frequency`**: Proportional share/frequency of the restaurant's city in the dataset.
- **`log_votes`**: Skew-reduced log transformation of raw votes.
- **`spending_band`**: Quintile-based price grouping.
- Binary service flags (`has_booking`, `has_delivery`).

## 🧠 Classifiers Used
Three incremental classification models are trained to evaluate the strength and non-linearity of the dataset:
1. **Logistic Regression** (Baseline model)
2. **Gradient Boosting** (To iteratively trace errors)
3. **Random Forest** (For ensemble decision trees and feature importance measuring)

## 📈 Evaluation Results
Based on a test execution mapping across the top 15 cuisines:

| Classifier | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| Logistic Regression | ~ 40.28% | ~ 31.05% | 40.28% | 29.64% |
| **Random Forest** *(Best)* | **~ 43.82%** | **~ 41.00%** | **43.82%** | **37.69%** |
| Gradient Boosting | ~ 42.17% | ~ 37.48% | 42.17% | 36.97% |

*The relatively low multi-class accuracy stems from heavy class overlap (e.g., North Indian vs. Mughlai restaurants sharing similar structured attributes). Tree-based models outperformed linear estimators consistently.*

## 🖼 Visualizations Generated
Running `cuisine_classification.py` will yield the following plots for deeper analytical contexts:
- `cuisine_distribution.png`: Bar chart mapping the true distribution of retained top continuous classes.
- `confusion_matrix.png`: A comprehensive view of correctly and incorrectly predicted test samples.
- `feature_importance_clf.png`: Ranking feature impacts (e.g. tracking `city_frequency` and `Longitude`).
- `model_comparison.png`: Visual diagnostic tracing the accuracy vs F1-score of the evaluated models.

## 🚀 How to Run
Ensure the prerequisite libraries are installed:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

Update the `DATA_PATH` relative to your directory, then execute the file:
```bash
python cuisine_classification.py
```
