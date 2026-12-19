# Heart disease prediction: from data to model

Coursework for **Artificial Intelligence** at the Technical University of Košice (TUKE).
The project and its written defence got the **maximum score**.

The notebook is written in Slovak. It goes through the whole machine-learning process on
918 patients: cleaning the data, exploring it, training and comparing classifiers, choosing
a decision threshold by the cost of errors, and clustering.

## Results

| | |
|---|---|
| Data | 918 patients, 11 features, target `HeartDisease` (55 % sick) |
| Split | 688 train / 230 test, stratified, test used only once at the end |
| Final model | random forest (300 trees, depth 5), threshold 0.25 |
| Test recall | **0.969**: 4 of 127 sick patients missed |
| Test ROC AUC | **0.923** |
| Test accuracy | 0.826 ± 0.049 |

## What is inside

- **Hidden missing values.** `Cholesterol = 0` in 172 patients and `RestingBP = 0` in one are
  physically impossible, so they become NaN and are filled with the median inside the pipeline,
  plus a "was missing" indicator.
- **No data leakage.** All preprocessing (imputation, one-hot encoding, scaling) lives in a
  scikit-learn `Pipeline` and is fitted on the training folds only.
- **Model comparison** with stratified 5-fold cross-validation and `GridSearchCV`:
  a dummy baseline, a one-level tree, k-NN (k = 1…31, with and without scaling),
  a decision tree (depth 1…10) and a random forest.

  | Model (CV on train) | ROC AUC |
  |---|---|
  | Dummy | 0.500 |
  | k-NN, k = 21, scaled | 0.920 |
  | Decision tree, depth 3 | 0.904 |
  | **Random forest** | **0.933** |

- **Threshold by the cost of errors.** A missed sick patient costs 5 false alarms, so the
  threshold is chosen from out-of-fold probabilities to minimise the total cost: 0.25 instead of 0.5.
- **Error analysis** of the false negatives and false positives on the test set.
- **Clustering** of all patients on numeric features: k-means (k = 2 by the silhouette score; the elbow is not clear),
  comparison without scaling and with Ward's method (ARI), and PCA plots. One cluster has
  77 % sick patients, the other 35 %.

## Run it

1. Download `heart.csv` from the
   [Heart Failure Prediction dataset](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction)
   on Kaggle and put it next to the notebook.
2. Install the packages and open the notebook:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\jupyter.exe notebook heart_disease.ipynb
```

All outputs are saved in the notebook, so you can also read it on GitHub without running it.

**Stack:** Python · pandas · NumPy · scikit-learn · matplotlib · seaborn · Jupyter
