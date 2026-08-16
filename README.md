# Food Product Classification — ML Lab Exercise

A machine learning coursework exercise comparing classification algorithms and implementing two foundational concept-learning algorithms, using a small toy dataset of food products labeled as "good" or "bad."

**Note:** This is a lab/coursework exercise, not a full project — built to practice and compare core ML algorithms on a small dataset.

## What it does

- Loads a small dataset of food products with categorical features (taste, smell, texture, packaging)
- Encodes categorical features using `LabelEncoder`
- Trains and compares three classifiers: **KNN**, **Decision Tree**, and **SVM**
- Implements **Find-S** and **Candidate Elimination** — two classic concept-learning algorithms — from scratch
- Visualizes results: decision tree plot, confusion matrix, label distribution (bar chart, pie chart), feature histogram, and a scatter plot

## Tech Stack

- pandas, NumPy
- scikit-learn (KNN, Decision Tree, SVM, preprocessing, metrics)
- matplotlib, seaborn

## Files

- `food.py` — main script: data loading, model training, evaluation, and visualizations
- `food_data.csv` — small sample dataset of food products with taste/smell/texture/packaging features and a good/bad label

## Setup

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
python food.py
```

## Author

Haseena Banu
