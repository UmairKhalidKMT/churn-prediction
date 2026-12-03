# Telco Customer Churn Prediction

## 1. Problem
Telecom providers face recurring revenue loss when customers cancel subscriptions. With a 26.5% churn rate, a model that always predicts "stays" would be about 73.5% accurate, so accuracy alone hides poor minority-class performance. This project predicts customer churn risk so retention teams can reach at-risk customers proactively.

## 2. Dataset
- **Source & Size:** Telco Customer Churn dataset on Kaggle (`7,043` total records; `1,409` held-out test records, of which `374` are churners) covering demographics, services, contract terms, and billing: [Telco Customer Churn on Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).
- **Data Cleaning & Imbalance:** Converted `TotalCharges` from string to numeric (coercing blank strings for zero-tenure customers to `NaN` for imputation), dropped `customerID`, and used stratified `80/20` train/test splitting plus `5`-fold stratified cross-validation to preserve the 26.5% churn ratio.

## 3. Approach
- **Leak-Free Pipeline:** Built an end-to-end `Pipeline` with a `ColumnTransformer` that imputes missing values (`SimpleImputer`), scales numeric features (`StandardScaler`), and one-hot encodes categorical features (`OneHotEncoder` with `handle_unknown="ignore"`), so every preprocessing step is fitted inside cross-validation and training splits.
- **Models Compared & Tuned:** Compared **Logistic Regression**, **Random Forest**, **Gradient Boosting**, and **XGBoost** using `5`-fold stratified cross-validation on F1 and ROC-AUC, then tuned the top model by CV ROC-AUC with `RandomizedSearchCV` (`20` iterations). Feature impact was measured with permutation importance.
- **Leak-Free Threshold Selection:** The decision threshold is chosen from **out-of-fold predictions** on the training set (`cross_val_predict`), not from the test set. The rule is: pick the threshold with the highest churn recall subject to precision >= `0.50`, meaning at least half of the customers contacted should be real churners. The threshold is then frozen, and train.py uses the test set once, for final reporting. (The notebook's exploratory comparisons and permutation importance also use the test set and are shown for reference only.) It is saved alongside the model in `churn_model.joblib`, so `predict.py` always uses the same value as training.

## 4. Results

### Model comparison (5-fold CV on the training split)

| Model | F1 Mean | ROC-AUC Mean | ROC-AUC Std |
| :--- | :---: | :---: | :---: |
| **Gradient Boosting** | `0.5902` | **`0.8478`** | `0.0122` |
| Logistic Regression | `0.5923` | `0.8461` | `0.0125` |
| XGBoost | `0.5544` | `0.8229` | `0.0084` |
| Random Forest | `0.5455` | `0.8202` | `0.0128` |

Gradient Boosting ranked first by CV ROC-AUC. Its margin over Logistic Regression (`0.0017`) is far smaller than the fold-to-fold standard deviation (about `0.012`), and Logistic Regression has a slightly higher mean F1, so the two models perform about equally on this dataset.

### Final model on the held-out test set (`1,409` rows)

The tuned Gradient Boosting model (`n_estimators=100`, `learning_rate=0.05`, `max_depth=3`, `subsample=0.85`, `min_samples_leaf=5`) was evaluated at the out-of-fold threshold of `0.228`:

| Metric (Churn = 1) | Value |
| :--- | :---: |
| ROC-AUC | `0.8462` |
| Precision | `0.5016` |
| Recall | `0.8182` |
| F1 | `0.6220` |
| Accuracy (overall) | `0.74` |

Confusion matrix on the test set:

| | Predicted: stays | Predicted: churns |
| :--- | :---: | :---: |
| **Actually stayed** (1,035) | `731` | `304` |
| **Actually churned** (374) | `68` | `306` |

At this operating point the model catches about 82% of churners (`306` of `374`), and about half of the customers it flags actually churn. About 3 in 10 loyal customers (`304` of `1,035`) would receive a retention offer they did not need. This trade-off assumes that missing a churner costs more than offering a retention incentive to someone who would have stayed. If retention offers are expensive, raise the precision floor in `train.py`.

The threshold never saw the test set. Test precision (`0.5016`) landed on the `0.50` floor used with out-of-fold data, and test ROC-AUC (`0.8462`) is close to CV ROC-AUC (`0.8478`), which suggests the out-of-fold estimate transferred well. With about `610` flagged customers, the 95% range on precision is roughly `0.46` to `0.54`, so a few points of difference would also be within noise.

### Earlier notebook experiments (default models, test set, threshold `0.50`)

| Model / Variant | ROC-AUC | Precision (Churn=1) | Recall (Churn=1) | F1 (Churn=1) |
| :--- | :---: | :---: | :---: | :---: |
| Gradient Boosting (Default) | `0.8434` | `0.6735` | `0.5241` | `0.5895` |
| Gradient Boosting (Balanced Sample Weights) | `0.8431` | `0.5149` | `0.7834` | `0.6214` |
| Logistic Regression (`class_weight="balanced"`) | `0.8413` | `0.5043` | `0.7834` | `0.6136` |

These come from the notebook and are shown for reference only. Models were selected with cross-validation on the training split, not with these numbers.

> An earlier version of this project reported a custom threshold of `0.30`, which was picked by inspecting the precision-recall curve on the test set. That is a form of leakage, so it has been replaced by the out-of-fold threshold above.

![ROC Curve — Tuned Gradient Boosting](assets/roc_curve.png)

![Precision-Recall curve (out-of-fold) with the chosen threshold](assets/pr_curve.png)

### Limitations
- **Precision sits right at the floor.** The selection rule maximizes recall subject to precision >= `0.50`, so on new data precision may drift below it. A higher floor (for example `0.55`) gives more margin.
- **The out-of-fold estimate is slightly optimistic.** Hyperparameters were tuned on the same training data that the out-of-fold predictions use.
- **The threshold is a business choice, not a cost-optimised one.** No cost matrix was used. Probabilities were not checked for calibration.
- **Small test set.** Results come from one split, with `374` churners in the test set.
- **Tuning gave little gain.** Tuned Gradient Boosting reached test ROC-AUC `0.8462` against `0.8434` for the default model, and this dataset appears to plateau around `0.85`.

## 5. Key Findings

Permutation importance (`10` repeats, drop in test ROC-AUC) shows which features the model relies on most. It measures predictive importance, not cause and effect.

- **Contract type and tenure are the most important predictors.** `Contract` had a mean ROC-AUC drop of `0.0783` (std `0.0050`) and `tenure` had a mean drop of `0.0464` (std `0.0026`), more than any other feature.
- **Service tier and monthly charges come next.** `InternetService` (`0.0100`, std `0.0045`) and `MonthlyCharges` (`0.0058`, std `0.0026`).
- **Protective add-ons give a smaller signal.** `OnlineSecurity` (`0.0065`, std `0.0016`) and `TechSupport` (`0.0044`, std `0.0016`).

Churn rate by group in the full dataset:

| Feature | Group | Churn rate |
|---|---|---|
| Contract | Month-to-month | 42.7% |
| Contract | One year | 11.3% |
| Contract | Two year | 2.8% |
| InternetService | DSL | 19.0% |
| InternetService | Fiber optic | 41.9% |
| InternetService | No | 7.4% |
| OnlineSecurity | No | 41.8% |
| OnlineSecurity | No internet service | 7.4% |
| OnlineSecurity | Yes | 14.6% |
| TechSupport | No | 41.6% |
| TechSupport | No internet service | 7.4% |
| TechSupport | Yes | 15.2% |

## 6. How to Run
```powershell
pip install -r requirements.txt
```

Download the dataset from the Kaggle link above and save it as `data/customer_churn.csv`. Then:

```powershell
python src/train.py          # trains, selects the threshold from OOF predictions, saves model + threshold
python src/predict.py        # scores a sample customer using the saved threshold
python -m pytest -v
```

Prediction output:

```python
{'churn_probability': 0.7414, 'churn_prediction': 1, 'threshold': 0.2276}
```

The saved artifact is a dictionary, `{"model": <fitted Pipeline>, "threshold": <float>}`. `predict.py` uses the saved threshold unless you pass `threshold=` explicitly, and raises an error if no threshold is available. Re-run `train.py` after any change to the data or model so the threshold stays in sync. A saved model also depends on the scikit-learn version it was trained with, so retrain if you change versions.

## 7. Project Structure
churn-prediction/
├── assets/
│   ├── pr_curve.png            # out-of-fold PR curve with the chosen threshold
│   └── roc_curve.png           # test-set ROC curve
├── data/
│   └── customer_churn.csv      # download from Kaggle (see How to Run)
├── models/
│   └── churn_model.joblib      # {"model": Pipeline, "threshold": float}
├── notebooks/
│   └── churn-prediction.ipynb  # exploratory analysis
├── reports/
│   └── figures/
│       └── permutation_importance.png
├── src/
│   ├── predict.py
│   └── train.py
├── tests/
│   └── test_pipeline.py
├── README.md
└── requirements.txt