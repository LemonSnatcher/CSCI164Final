# Summary Report: CSCI164Final


## Executive Summary
This project compares supervised machine learning models across three benchmark datasets: Breast Cancer Wisconsin Diagnostic, Wine Recognition, and Diabetes Progression. The project uses scikit-learn pipelines, train/test validation, GridSearchCV hyperparameter tuning, and task-appropriate metrics.

## Datasets
- **Breast Cancer Wisconsin Diagnostic:** binary classification using image-derived tumor features.
- **Wine Recognition:** multiclass classification using chemical measurements.
- **Diabetes Progression:** regression using clinical variables to predict disease progression.

## Methods
Classification models included Logistic Regression, k-Nearest Neighbors, and Decision Tree. Regression models included Ridge Regression, k-Nearest Neighbors Regressor, and Decision Tree Regressor. All workflows used imputation, scaling where appropriate, 5-fold cross-validation, and held-out test evaluation.

## Best Classification Results
| dataset                            | model               |   accuracy |   f1_weighted |   roc_auc |
|:-----------------------------------|:--------------------|-----------:|--------------:|----------:|
| Breast Cancer Wisconsin Diagnostic | Logistic Regression |      0.982 |         0.982 |     0.995 |
| Wine Recognition                   | Logistic Regression |      1     |         1     |     1     |

## Best Regression Results
| dataset              | model            |    mae |   rmse |    r2 |
|:---------------------|:-----------------|-------:|-------:|------:|
| Diabetes Progression | Ridge Regression | 42.857 | 53.626 | 0.457 |

## Literature Comparison
Wolberg, Street, and Mangasarian reported high diagnostic performance on the Wisconsin Diagnostic Breast Cancer dataset using engineered nuclear features and specialized classification methods. The best scikit-learn model in this project is broadly consistent with that prior work because the same dataset contains highly informative numeric features. Differences are expected because this project uses a compact model set, a single 80/20 train/test split, and general-purpose model selection.

## Conclusions
The classification datasets produced strong performance, especially when feature scaling was paired with Logistic Regression or k-Nearest Neighbors. The Diabetes regression task was harder, reflecting the noisier relationship between clinical variables and disease progression. Overall, the project demonstrates a complete machine learning workflow: exploration, preprocessing, modeling, tuning, visual evaluation, and critical interpretation.

## References
- Wolberg, W. H., Street, W. N., & Mangasarian, O. L. (1995). Breast cancer diagnosis and prognosis via linear programming. Operations Research, 43(4), 570–577.
- UCI Machine Learning Repository. Breast Cancer Wisconsin Diagnostic and Wine datasets.
- Efron, B., Hastie, T., Johnstone, I., & Tibshirani, R. (2004). Least Angle Regression. Annals of Statistics, 32(2), 407–499.
- Pedregosa, F., Varoquaux, G., Gramfort, A., et al. (2011). Scikit-learn: Machine Learning in Python. JMLR, 12, 2825–2830.
