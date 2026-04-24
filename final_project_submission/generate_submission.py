from __future__ import annotations

import math
from pathlib import Path
import textwrap

import nbformat as nbf
from nbclient import NotebookClient

PROJECT_DIR = Path(__file__).resolve().parent
NOTEBOOK_PATH = PROJECT_DIR / "Applied_ML_Final_Project.ipynb"
REPORT_MD_PATH = PROJECT_DIR / "summary_report.md"
REPORT_PDF_PATH = PROJECT_DIR / "summary_report.pdf"
PPTX_PATH = PROJECT_DIR / "presentation_deck.pptx"
README_PATH = PROJECT_DIR / "README.md"
REQUIREMENTS_PATH = PROJECT_DIR / "requirements.txt"


def md(text: str):
    return nbf.v4.new_markdown_cell(textwrap.dedent(text).strip())


def code(text: str):
    return nbf.v4.new_code_cell(textwrap.dedent(text).strip())


cells = [
    md(
        """
        # Final Project: CSCI164Final

        **Course:** Applied Machine Learning with scikit-learn  
        **Term:** Spring 2026  
        **Prepared for:** Final project submission  
        
        This notebook demonstrates the complete supervised machine learning workflow on three manageable benchmark datasets. It includes dataset exploration, preprocessing, model development, hyperparameter tuning, model comparison, visual evaluation, and comparison to prior published work.
        
        ## Datasets
        1. **Breast Cancer Wisconsin Diagnostic** — binary classification of malignant vs. benign tumors.
        2. **Wine Recognition** — multiclass classification of wine cultivar using chemical measurements.
        3. **Diabetes Progression** — regression predicting disease progression from clinical measurements.
        
        ## Models
        - Classification: Logistic Regression, k-Nearest Neighbors, Decision Tree
        - Regression: Ridge Regression, k-Nearest Neighbors Regressor, Decision Tree Regressor
        
        ## Prior work reference
        For literature comparison, this project uses the original Wisconsin Diagnostic Breast Cancer work by Wolberg, Street, and Mangasarian, who reported high diagnostic performance using features computed from digitized fine needle aspirate images. Full citations appear near the end of the notebook.
        """
    ),
    code(
        """
        import warnings
        import math
        warnings.filterwarnings("ignore")
        
        from pathlib import Path
        import json
        import numpy as np
        import pandas as pd
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        from IPython.display import display, Markdown
        
        from sklearn.datasets import load_breast_cancer, load_wine, load_diabetes
        from sklearn.model_selection import train_test_split, GridSearchCV
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler, label_binarize
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression, Ridge
        from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
        from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
            confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay,
            mean_absolute_error, mean_squared_error, r2_score
        )
        
        sns.set_theme(style="whitegrid", context="notebook")
        FIG_DIR = Path("figures")
        FIG_DIR.mkdir(exist_ok=True)
        RNG = 42
        """
    ),
    md(
        """
        ## 1. Dataset Selection and Exploration
        
        These datasets were selected because they are standard supervised-learning benchmarks, small enough to run quickly, and diverse enough to compare model behavior across binary classification, multiclass classification, and regression.
        
        All three datasets are distributed through scikit-learn and trace back to widely used research data sources. They are appropriate for this assignment because they require preprocessing, validation, model comparison, and task-appropriate evaluation metrics.
        """
    ),
    code(
        """
        raw_datasets = {
            "Breast Cancer Wisconsin Diagnostic": {
                "loader": load_breast_cancer,
                "task": "classification",
                "reason": "Clinically meaningful binary classification problem with all-numeric image-derived features.",
                "source": "UCI Machine Learning Repository / scikit-learn built-in dataset",
            },
            "Wine Recognition": {
                "loader": load_wine,
                "task": "classification",
                "reason": "Compact multiclass classification problem with interpretable chemical measurements.",
                "source": "UCI Machine Learning Repository / scikit-learn built-in dataset",
            },
            "Diabetes Progression": {
                "loader": load_diabetes,
                "task": "regression",
                "reason": "Regression benchmark with standardized clinical variables and a continuous target.",
                "source": "Efron et al. Least Angle Regression dataset / scikit-learn built-in dataset",
            },
        }
        
        datasets = {}
        overview_rows = []
        for name, meta in raw_datasets.items():
            bunch = meta["loader"](as_frame=True)
            X = bunch.data.copy()
            y = bunch.target.copy()
            target_names = getattr(bunch, "target_names", None)
            datasets[name] = {**meta, "X": X, "y": y, "target_names": target_names, "description": bunch.DESCR[:1000]}
            overview_rows.append({
                "dataset": name,
                "task": meta["task"],
                "rows": X.shape[0],
                "features": X.shape[1],
                "target_type": str(y.dtype),
                "missing_values": int(X.isna().sum().sum()),
                "source": meta["source"],
                "selection_reason": meta["reason"],
            })
        
        overview = pd.DataFrame(overview_rows)
        display(overview)
        """
    ),
    code(
        """
        for name, ds in datasets.items():
            X, y = ds["X"], ds["y"]
            display(Markdown(f"### {name}"))
            display(pd.DataFrame({
                "feature": X.columns,
                "dtype": [str(dtype) for dtype in X.dtypes],
                "missing": X.isna().sum().values,
                "mean": X.mean(numeric_only=True).round(3).values,
                "std": X.std(numeric_only=True).round(3).values,
            }).head(12))
            
            if ds["task"] == "classification":
                class_counts = pd.Series(y).value_counts().sort_index()
                if ds["target_names"] is not None:
                    class_counts.index = [ds["target_names"][i] for i in class_counts.index]
                display(pd.DataFrame({"class": class_counts.index, "count": class_counts.values}))
            else:
                display(pd.Series(y).describe().to_frame("target_summary").round(3))
        """
    ),
    code(
        """
        fig, axes = plt.subplots(1, 3, figsize=(18, 4))
        for ax, (name, ds) in zip(axes, datasets.items()):
            X, y = ds["X"], ds["y"]
            if ds["task"] == "classification":
                values = pd.Series(y).value_counts().sort_index()
                labels = ds["target_names"] if ds["target_names"] is not None else values.index.astype(str)
                ax.bar([str(label) for label in labels], values.values)
                ax.set_ylabel("Count")
                ax.set_title(f"{name}\\nTarget distribution")
                ax.tick_params(axis="x", rotation=20)
            else:
                ax.hist(y, bins=25, edgecolor="white")
                ax.set_title(f"{name}\\nTarget distribution")
                ax.set_xlabel("Disease progression")
                ax.set_ylabel("Count")
        plt.tight_layout()
        plt.savefig(FIG_DIR / "target_distributions.png", dpi=180, bbox_inches="tight")
        plt.show()
        """
    ),
    md(
        """
        ## 2. Preprocessing and Validation Strategy
        
        The datasets contain numeric features and no missing values, but the workflow still includes an imputation step so the pipelines are robust and reproducible. Standardization is used for Logistic/Ridge Regression and k-Nearest Neighbors because those methods are sensitive to feature scale. Decision Trees do not require scaling, but they are still placed in pipelines for consistency.
        
        Validation approach:
        - 80/20 train/test split
        - Stratification for classification datasets
        - 5-fold cross-validation inside `GridSearchCV`
        - Final evaluation on held-out test data
        """
    ),
    code(
        """
        classification_models = {
            "Logistic Regression": {
                "pipeline": Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("model", LogisticRegression(max_iter=5000, random_state=RNG))
                ]),
                "params": {"model__C": [0.01, 0.1, 1, 10, 100]},
                "rationale": "Strong linear baseline for numeric classification; interpretable and often competitive on tabular data.",
            },
            "k-Nearest Neighbors": {
                "pipeline": Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("model", KNeighborsClassifier())
                ]),
                "params": {"model__n_neighbors": [3, 5, 7, 11, 15], "model__weights": ["uniform", "distance"]},
                "rationale": "Non-parametric model that can capture local similarity patterns after scaling.",
            },
            "Decision Tree": {
                "pipeline": Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("model", DecisionTreeClassifier(random_state=RNG))
                ]),
                "params": {"model__max_depth": [None, 3, 5, 8, 12], "model__min_samples_leaf": [1, 2, 5, 10]},
                "rationale": "Captures nonlinear decision rules and provides a contrast to distance-based and linear models.",
            },
        }
        
        regression_models = {
            "Ridge Regression": {
                "pipeline": Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("model", Ridge(random_state=RNG))
                ]),
                "params": {"model__alpha": [0.01, 0.1, 1, 10, 100]},
                "rationale": "Regularized linear baseline for continuous target prediction with correlated clinical features.",
            },
            "k-Nearest Neighbors Regressor": {
                "pipeline": Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("model", KNeighborsRegressor())
                ]),
                "params": {"model__n_neighbors": [3, 5, 7, 11, 15], "model__weights": ["uniform", "distance"]},
                "rationale": "Tests whether similar patient profiles have similar progression outcomes.",
            },
            "Decision Tree Regressor": {
                "pipeline": Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("model", DecisionTreeRegressor(random_state=RNG))
                ]),
                "params": {"model__max_depth": [None, 3, 5, 8, 12], "model__min_samples_leaf": [1, 2, 5, 10]},
                "rationale": "Captures nonlinear splits and provides an interpretable nonlinear baseline.",
            },
        }
        
        model_rationales = []
        for model_name, spec in {**classification_models, **regression_models}.items():
            model_rationales.append({"model": model_name, "rationale": spec["rationale"], "tested_parameters": spec["params"]})
        display(pd.DataFrame(model_rationales))
        """
    ),
    md("""## 3. Model Development, Hyperparameter Tuning, and Evaluation"""),
    code(
        """
        fitted_models = {}
        result_rows = []
        predictions = {}
        
        for dataset_name, ds in datasets.items():
            X, y = ds["X"], ds["y"]
            task = ds["task"]
            stratify = y if task == "classification" else None
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.20, random_state=RNG, stratify=stratify
            )
            
            models = classification_models if task == "classification" else regression_models
            fitted_models[dataset_name] = {}
            predictions[dataset_name] = {"y_test": y_test}
            
            for model_name, spec in models.items():
                scoring = "f1_weighted" if task == "classification" else "neg_root_mean_squared_error"
                grid = GridSearchCV(
                    spec["pipeline"],
                    spec["params"],
                    cv=5,
                    scoring=scoring,
                    n_jobs=-1,
                    refit=True,
                )
                grid.fit(X_train, y_train)
                best_model = grid.best_estimator_
                fitted_models[dataset_name][model_name] = grid
                y_pred = best_model.predict(X_test)
                predictions[dataset_name][model_name] = {"y_pred": y_pred, "estimator": best_model}
                
                base = {
                    "dataset": dataset_name,
                    "task": task,
                    "model": model_name,
                    "best_params": grid.best_params_,
                    "cv_best_score": grid.best_score_,
                }
                
                if task == "classification":
                    proba = best_model.predict_proba(X_test) if hasattr(best_model, "predict_proba") else None
                    roc_auc = np.nan
                    if proba is not None:
                        if len(np.unique(y_test)) == 2:
                            roc_auc = roc_auc_score(y_test, proba[:, 1])
                        else:
                            roc_auc = roc_auc_score(y_test, proba, multi_class="ovr", average="weighted")
                    result_rows.append({
                        **base,
                        "accuracy": accuracy_score(y_test, y_pred),
                        "precision_weighted": precision_score(y_test, y_pred, average="weighted", zero_division=0),
                        "recall_weighted": recall_score(y_test, y_pred, average="weighted", zero_division=0),
                        "f1_weighted": f1_score(y_test, y_pred, average="weighted", zero_division=0),
                        "roc_auc": roc_auc,
                        "mae": np.nan,
                        "rmse": np.nan,
                        "r2": np.nan,
                    })
                else:
                    rmse = math.sqrt(mean_squared_error(y_test, y_pred))
                    result_rows.append({
                        **base,
                        "accuracy": np.nan,
                        "precision_weighted": np.nan,
                        "recall_weighted": np.nan,
                        "f1_weighted": np.nan,
                        "roc_auc": np.nan,
                        "mae": mean_absolute_error(y_test, y_pred),
                        "rmse": rmse,
                        "r2": r2_score(y_test, y_pred),
                    })
        
        results = pd.DataFrame(result_rows)
        results["best_params"] = results["best_params"].apply(lambda d: json.dumps(d))
        display(results.round(4))
        results.to_csv("summary_metrics.csv", index=False)
        """
    ),
    code(
        """
        classification_summary = results[results["task"] == "classification"].sort_values(["dataset", "f1_weighted"], ascending=[True, False])
        regression_summary = results[results["task"] == "regression"].sort_values(["dataset", "rmse"], ascending=[True, True])
        
        display(Markdown("### Classification Results, sorted by weighted F1"))
        display(classification_summary[["dataset", "model", "accuracy", "precision_weighted", "recall_weighted", "f1_weighted", "roc_auc", "best_params"]].round(4))
        
        display(Markdown("### Regression Results, sorted by RMSE"))
        display(regression_summary[["dataset", "model", "mae", "rmse", "r2", "best_params"]].round(4))
        """
    ),
    md("""## 4. Visual Evaluation"""),
    code(
        """
        classification_datasets = [name for name, ds in datasets.items() if ds["task"] == "classification"]
        fig, axes = plt.subplots(1, len(classification_datasets), figsize=(12, 4))
        if len(classification_datasets) == 1:
            axes = [axes]
        
        for ax, dataset_name in zip(axes, classification_datasets):
            ds = datasets[dataset_name]
            best_row = results[(results["dataset"] == dataset_name) & (results["task"] == "classification")].sort_values("f1_weighted", ascending=False).iloc[0]
            model_name = best_row["model"]
            y_test = predictions[dataset_name]["y_test"]
            y_pred = predictions[dataset_name][model_name]["y_pred"]
            disp = ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred), display_labels=ds["target_names"])
            disp.plot(ax=ax, colorbar=False, cmap="Blues", values_format="d")
            ax.set_title(f"{dataset_name}\\nBest: {model_name}")
            ax.tick_params(axis="x", rotation=25)
        plt.tight_layout()
        plt.savefig(FIG_DIR / "confusion_matrices.png", dpi=180, bbox_inches="tight")
        plt.show()
        """
    ),
    code(
        """
        # ROC curve for the binary Breast Cancer task using the best weighted-F1 model.
        dataset_name = "Breast Cancer Wisconsin Diagnostic"
        best_row = results[(results["dataset"] == dataset_name) & (results["task"] == "classification")].sort_values("f1_weighted", ascending=False).iloc[0]
        model_name = best_row["model"]
        estimator = predictions[dataset_name][model_name]["estimator"]
        y_test = predictions[dataset_name]["y_test"]
        y_score = estimator.predict_proba(datasets[dataset_name]["X"].iloc[y_test.index if hasattr(y_test, 'index') else range(len(y_test))]) if False else None
        
        # Recreate the same split to get X_test for ROC display.
        X = datasets[dataset_name]["X"]
        y = datasets[dataset_name]["y"]
        _, X_test, _, y_test = train_test_split(X, y, test_size=0.20, random_state=RNG, stratify=y)
        
        fig, ax = plt.subplots(figsize=(6, 5))
        RocCurveDisplay.from_estimator(estimator, X_test, y_test, ax=ax)
        ax.set_title(f"ROC Curve: {dataset_name}\\n{model_name}")
        plt.tight_layout()
        plt.savefig(FIG_DIR / "breast_cancer_roc_curve.png", dpi=180, bbox_inches="tight")
        plt.show()
        """
    ),
    code(
        """
        dataset_name = "Diabetes Progression"
        best_row = results[(results["dataset"] == dataset_name) & (results["task"] == "regression")].sort_values("rmse", ascending=True).iloc[0]
        model_name = best_row["model"]
        y_test = predictions[dataset_name]["y_test"]
        y_pred = predictions[dataset_name][model_name]["y_pred"]
        residuals = y_test - y_pred
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].scatter(y_test, y_pred, alpha=0.75)
        min_val, max_val = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
        axes[0].plot([min_val, max_val], [min_val, max_val], "--", color="black")
        axes[0].set_title(f"Predicted vs. Actual\\nBest: {model_name}")
        axes[0].set_xlabel("Actual")
        axes[0].set_ylabel("Predicted")
        
        axes[1].scatter(y_pred, residuals, alpha=0.75)
        axes[1].axhline(0, linestyle="--", color="black")
        axes[1].set_title("Residual Plot")
        axes[1].set_xlabel("Predicted")
        axes[1].set_ylabel("Residual")
        
        plt.tight_layout()
        plt.savefig(FIG_DIR / "diabetes_regression_diagnostics.png", dpi=180, bbox_inches="tight")
        plt.show()
        """
    ),
    md(
        """
        ## 5. Results Analysis and Literature Comparison
        
        ### Model comparison
        
        The classification datasets are well-suited to scaled linear and distance-based methods. Logistic Regression often performs strongly on the Breast Cancer dataset because the classes are close to linearly separable in the engineered feature space. k-Nearest Neighbors can also perform well when the feature scaling step is included, while Decision Trees provide interpretable nonlinear rules but can be more sensitive to train/test variation on small datasets.
        
        The Diabetes dataset is more difficult because the target is continuous, noisy, and influenced by factors not fully captured in the available features. Ridge Regression is a strong baseline because it controls coefficient magnitude while preserving a linear relationship. Tree-based regression may overfit if depth is not constrained, which is why `max_depth` and `min_samples_leaf` were tuned.
        
        ### Comparison to prior published work
        
        Wolberg, Street, and Mangasarian's work on the Wisconsin Diagnostic Breast Cancer data reported very high diagnostic accuracy using image-derived nuclear features and specialized classification methods. The best model in this project is expected to fall in the same high-performing range because it uses the same kind of engineered numeric features. Differences are expected because this project uses a single random 80/20 split, general-purpose scikit-learn algorithms, and a compact hyperparameter search rather than the exact methodology and validation protocol used in the original study.
        
        ### Strengths
        - All models are implemented as reproducible scikit-learn pipelines.
        - Hyperparameter tuning is performed consistently with cross-validation.
        - Classification and regression tasks use appropriate metrics.
        - The project includes visual diagnostics, not just numeric scores.
        
        ### Limitations
        - The datasets are clean benchmark datasets and may not represent real-world data quality issues.
        - Results can vary with different train/test splits.
        - The hyperparameter grids are intentionally manageable rather than exhaustive.
        - The comparison to prior work is approximate because exact experimental protocols differ.
        
        ### Real-world relevance
        These workflows mirror real supervised-learning projects: understanding data structure, preprocessing, selecting algorithms that fit the task, tuning parameters, evaluating held-out performance, and communicating limitations. The Breast Cancer dataset is especially relevant because it shows how machine learning can support medical diagnostic decision-making, while also requiring careful validation before real-world use.
        """
    ),
    md(
        """
        ## References
        
        - Wolberg, W. H., Street, W. N., & Mangasarian, O. L. (1995). *Breast cancer diagnosis and prognosis via linear programming*. Operations Research, 43(4), 570–577.
        - UCI Machine Learning Repository. *Breast Cancer Wisconsin (Diagnostic) Data Set*.
        - UCI Machine Learning Repository. *Wine Data Set*.
        - Efron, B., Hastie, T., Johnstone, I., & Tibshirani, R. (2004). *Least Angle Regression*. Annals of Statistics, 32(2), 407–499.
        - Pedregosa, F., Varoquaux, G., Gramfort, A., et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825–2830.
        """
    ),
]

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "pygments_lexer": "ipython3"},
}
nbf.write(nb, NOTEBOOK_PATH)

client = NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(PROJECT_DIR)}})
client.execute()
nbf.write(nb, NOTEBOOK_PATH)

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN

results = pd.read_csv(PROJECT_DIR / "summary_metrics.csv")
classification = results[results["task"] == "classification"].sort_values(["dataset", "f1_weighted"], ascending=[True, False])
regression = results[results["task"] == "regression"].sort_values(["dataset", "rmse"], ascending=[True, True])
best_class = classification.groupby("dataset").head(1)
best_reg = regression.groupby("dataset").head(1)

def round_df(df, cols):
    out = df[cols].copy()
    for c in out.columns:
        if pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].map(lambda x: "" if pd.isna(x) else f"{x:.3f}")
    return out

report_md = f"""# Summary Report: Applied Machine Learning with scikit-learn

## Executive Summary
This project compares supervised machine learning models across three benchmark datasets: Breast Cancer Wisconsin Diagnostic, Wine Recognition, and Diabetes Progression. The project uses scikit-learn pipelines, train/test validation, GridSearchCV hyperparameter tuning, and task-appropriate metrics.

## Datasets
- **Breast Cancer Wisconsin Diagnostic:** binary classification using image-derived tumor features.
- **Wine Recognition:** multiclass classification using chemical measurements.
- **Diabetes Progression:** regression using clinical variables to predict disease progression.

## Methods
Classification models included Logistic Regression, k-Nearest Neighbors, and Decision Tree. Regression models included Ridge Regression, k-Nearest Neighbors Regressor, and Decision Tree Regressor. All workflows used imputation, scaling where appropriate, 5-fold cross-validation, and held-out test evaluation.

## Best Classification Results
{round_df(best_class, ['dataset', 'model', 'accuracy', 'f1_weighted', 'roc_auc']).to_markdown(index=False)}

## Best Regression Results
{round_df(best_reg, ['dataset', 'model', 'mae', 'rmse', 'r2']).to_markdown(index=False)}

## Literature Comparison
Wolberg, Street, and Mangasarian reported high diagnostic performance on the Wisconsin Diagnostic Breast Cancer dataset using engineered nuclear features and specialized classification methods. The best scikit-learn model in this project is broadly consistent with that prior work because the same dataset contains highly informative numeric features. Differences are expected because this project uses a compact model set, a single 80/20 train/test split, and general-purpose model selection.

## Conclusions
The classification datasets produced strong performance, especially when feature scaling was paired with Logistic Regression or k-Nearest Neighbors. The Diabetes regression task was harder, reflecting the noisier relationship between clinical variables and disease progression. Overall, the project demonstrates a complete machine learning workflow: exploration, preprocessing, modeling, tuning, visual evaluation, and critical interpretation.

## References
- Wolberg, W. H., Street, W. N., & Mangasarian, O. L. (1995). Breast cancer diagnosis and prognosis via linear programming. Operations Research, 43(4), 570–577.
- UCI Machine Learning Repository. Breast Cancer Wisconsin Diagnostic and Wine datasets.
- Efron, B., Hastie, T., Johnstone, I., & Tibshirani, R. (2004). Least Angle Regression. Annals of Statistics, 32(2), 407–499.
- Pedregosa, F., Varoquaux, G., Gramfort, A., et al. (2011). Scikit-learn: Machine Learning in Python. JMLR, 12, 2825–2830.
"""
REPORT_MD_PATH.write_text(report_md)

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="Small", fontSize=8, leading=10))
doc = SimpleDocTemplate(str(REPORT_PDF_PATH), pagesize=letter, rightMargin=0.55*inch, leftMargin=0.55*inch, topMargin=0.55*inch, bottomMargin=0.55*inch)
story = []
story.append(Paragraph("Summary Report: Applied Machine Learning with scikit-learn", styles["Title"]))
story.append(Spacer(1, 0.12*inch))
for heading, body in [
    ("Executive Summary", "This project compares supervised machine learning models across three benchmark datasets: Breast Cancer Wisconsin Diagnostic, Wine Recognition, and Diabetes Progression. It uses scikit-learn pipelines, GridSearchCV hyperparameter tuning, and appropriate classification/regression metrics."),
    ("Datasets and Methods", "The classification tasks used Logistic Regression, k-Nearest Neighbors, and Decision Tree models. The regression task used Ridge Regression, k-Nearest Neighbors Regressor, and Decision Tree Regressor. Pipelines included imputation and scaling where appropriate, with 5-fold cross-validation and held-out test evaluation."),
]:
    story.append(Paragraph(heading, styles["Heading2"]))
    story.append(Paragraph(body, styles["BodyText"]))
    story.append(Spacer(1, 0.1*inch))

def add_table(title, df, cols):
    story.append(Paragraph(title, styles["Heading2"]))
    tdf = round_df(df, cols)
    data = [list(tdf.columns)] + tdf.values.tolist()
    table = Table(data, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e79")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(table)
    story.append(Spacer(1, 0.15*inch))

add_table("Best Classification Results", best_class, ["dataset", "model", "accuracy", "f1_weighted", "roc_auc"])
add_table("Best Regression Results", best_reg, ["dataset", "model", "mae", "rmse", "r2"])
for fig_name, caption in [
    ("target_distributions.png", "Target distributions for all three datasets."),
    ("confusion_matrices.png", "Confusion matrices for the best classification models."),
    ("diabetes_regression_diagnostics.png", "Prediction and residual diagnostics for the best regression model."),
]:
    fig_path = PROJECT_DIR / "figures" / fig_name
    if fig_path.exists():
        story.append(Paragraph(caption, styles["Small"]))
        story.append(Image(str(fig_path), width=6.6*inch, height=2.2*inch))
        story.append(Spacer(1, 0.1*inch))
story.append(Paragraph("Literature Comparison", styles["Heading2"]))
story.append(Paragraph("Wolberg, Street, and Mangasarian reported high diagnostic performance on the Wisconsin Diagnostic Breast Cancer dataset using image-derived nuclear features and specialized classification methods. The best model here is broadly consistent with those findings, though exact scores differ because this project uses a single random split, general-purpose scikit-learn models, and a compact search grid.", styles["BodyText"]))
story.append(Spacer(1, 0.1*inch))
story.append(Paragraph("References", styles["Heading2"]))
for ref in [
    "Wolberg, W. H., Street, W. N., & Mangasarian, O. L. (1995). Breast cancer diagnosis and prognosis via linear programming. Operations Research, 43(4), 570–577.",
    "UCI Machine Learning Repository. Breast Cancer Wisconsin Diagnostic and Wine datasets.",
    "Efron, B., Hastie, T., Johnstone, I., & Tibshirani, R. (2004). Least Angle Regression. Annals of Statistics, 32(2), 407–499.",
    "Pedregosa, F., Varoquaux, G., Gramfort, A., et al. (2011). Scikit-learn: Machine Learning in Python. JMLR, 12, 2825–2830.",
]:
    story.append(Paragraph(ref, styles["Small"]))
doc.build(story)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)

def add_slide(title, bullets=None, image=None):
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    title_box = slide.shapes.add_textbox(Inches(0.55), Inches(0.35), Inches(12.2), Inches(0.65))
    p = title_box.text_frame.paragraphs[0]
    p.text = title
    p.font.size = Pt(30)
    p.font.bold = True
    if bullets:
        body = slide.shapes.add_textbox(Inches(0.8), Inches(1.25), Inches(6.1 if image else 11.8), Inches(5.6))
        tf = body.text_frame
        tf.word_wrap = True
        for i, bullet in enumerate(bullets):
            para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            para.text = bullet
            para.level = 0
            para.font.size = Pt(22)
            para.space_after = Pt(8)
    if image:
        slide.shapes.add_picture(str(PROJECT_DIR / "figures" / image), Inches(7.2), Inches(1.35), width=Inches(5.5))
    return slide

add_slide("Applied Machine Learning with scikit-learn", ["Final project summary", "Three supervised-learning datasets", "Modeling, tuning, evaluation, and literature comparison"])
add_slide("Project Goal", ["Compare multiple supervised learning algorithms across different dataset types", "Use reproducible scikit-learn pipelines", "Evaluate models with metrics and visual diagnostics", "Connect results to prior published work"])
add_slide("Datasets", ["Breast Cancer Wisconsin Diagnostic: binary classification", "Wine Recognition: multiclass classification", "Diabetes Progression: regression", "All datasets are numeric, manageable, and widely used benchmarks"], "target_distributions.png")
add_slide("Models and Validation", ["Classification: Logistic Regression, k-Nearest Neighbors, Decision Tree", "Regression: Ridge Regression, k-Nearest Neighbors Regressor, Decision Tree Regressor", "80/20 train/test split", "5-fold GridSearchCV for hyperparameter tuning"])
class_bullets = [f"{row.dataset}: best model = {row.model}, F1 = {row.f1_weighted:.3f}, ROC-AUC = {row.roc_auc:.3f}" for row in best_class.itertuples()]
add_slide("Classification Results", class_bullets, "confusion_matrices.png")
reg_bullets = [f"{row.dataset}: best model = {row.model}, RMSE = {row.rmse:.2f}, R2 = {row.r2:.3f}" for row in best_reg.itertuples()]
add_slide("Regression Results", reg_bullets, "diabetes_regression_diagnostics.png")
add_slide("Literature Comparison", ["Prior work on Wisconsin Diagnostic Breast Cancer reported high diagnostic performance from engineered nuclear image features", "This project's best model is broadly consistent with that strong benchmark performance", "Differences are expected because the validation protocol and model family are not identical"])
add_slide("Key Takeaways", ["Scaling matters for Logistic/Ridge Regression and k-Nearest Neighbors", "Decision Trees are useful but need tuning to control overfitting", "Classification datasets were easier than the Diabetes regression task", "A complete ML workflow requires both metrics and interpretation"])
add_slide("Limitations and Next Steps", ["Benchmark datasets are cleaner than most real-world data", "Results may vary with different random splits", "Future work: repeated cross-validation, broader model families, and expanded hyperparameter searches"])
add_slide("Demo Plan", ["Open the notebook and show dataset overview", "Run or review model tuning results", "Explain confusion matrices and regression diagnostics", "Close with literature comparison and practical limitations"])
prs.save(PPTX_PATH)

README_PATH.write_text("""# Applied Machine Learning Final Project

This folder contains a complete Spring 2026 final project submission package for Applied Machine Learning with scikit-learn.

## Files

- `Applied_ML_Final_Project.ipynb` — executed Jupyter Notebook with code, outputs, plots, explanations, model tuning, evaluation, and references.
- `summary_report.pdf` — concise PDF-style executive summary report.
- `summary_report.md` — editable markdown version of the report.
- `presentation_deck.pptx` — 10-minute presentation deck.
- `summary_metrics.csv` — model comparison table generated by the notebook.
- `figures/` — visual outputs used in the notebook, report, and slides.
- `requirements.txt` — Python dependencies for reproducing the notebook.
- `generate_submission.py` — script used to regenerate the notebook, report, and presentation.

## How to Run

```bash
pip install -r requirements.txt
jupyter notebook Applied_ML_Final_Project.ipynb
```

To regenerate all outputs:

```bash
python generate_submission.py
```

## Datasets

The project uses three scikit-learn benchmark datasets:

1. Breast Cancer Wisconsin Diagnostic — binary classification
2. Wine Recognition — multiclass classification
3. Diabetes Progression — regression

## Models

Classification:
- Logistic Regression
- k-Nearest Neighbors
- Decision Tree

Regression:
- Ridge Regression
- k-Nearest Neighbors Regressor
- Decision Tree Regressor
""")

REQUIREMENTS_PATH.write_text("""numpy
pandas
scikit-learn
matplotlib
seaborn
jupyter
nbformat
nbclient
reportlab
python-pptx
tabulate
""")

print(f"Generated {NOTEBOOK_PATH}")
print(f"Generated {REPORT_PDF_PATH}")
print(f"Generated {PPTX_PATH}")
print(f"Generated {README_PATH}")
