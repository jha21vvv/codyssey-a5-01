"""연체 위험 예측(분류) 모델 학습, 불균형 처리, GridSearchCV 앙상블 최적화 모듈."""

from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from src.config import CV_FOLDS, RANDOM_STATE, RF_PARAM_GRID
from src.data_pipeline import build_preprocessor, get_transformed_feature_names


def _evaluate_binary_classifier(
    model_name: str,
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> Dict[str, object]:
    """이진 분류 모델의 주요 성능 지표와 혼동 행렬을 계산한다."""
    return {
        "model_name": model_name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "y_pred": y_pred,
        "y_prob": y_prob,
    }


def train_and_evaluate_classification(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    param_grid: Dict[str, List] = None,
    cv_folds: int = CV_FOLDS,
) -> Dict[str, object]:
    """로지스틱 회귀(기본/가중치 균형)와 GridSearchCV 최적화 랜덤포레스트를 학습·평가한다."""
    grid = param_grid if param_grid is not None else RF_PARAM_GRID
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)

    model_results: List[Dict[str, object]] = []
    fitted_models: Dict[str, Pipeline] = {}

    # 1. 불균형 미처리 대조군: LogisticRegression (Default)
    lr_default_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )
    lr_default_pipe.fit(X_train, y_train)
    lr_default_pred = lr_default_pipe.predict(X_test)
    lr_default_prob = lr_default_pipe.predict_proba(X_test)[:, 1]
    model_results.append(
        _evaluate_binary_classifier(
            "LogisticRegression (Default)",
            y_test,
            lr_default_pred,
            lr_default_prob,
        )
    )
    fitted_models["LogisticRegression (Default)"] = lr_default_pipe

    # 2. 불균형 처리: LogisticRegression (class_weight='balanced')
    lr_balanced_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "model",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    lr_balanced_pipe.fit(X_train, y_train)
    lr_balanced_pred = lr_balanced_pipe.predict(X_test)
    lr_balanced_prob = lr_balanced_pipe.predict_proba(X_test)[:, 1]
    model_results.append(
        _evaluate_binary_classifier(
            "LogisticRegression (Balanced)",
            y_test,
            lr_balanced_pred,
            lr_balanced_prob,
        )
    )
    fitted_models["LogisticRegression (Balanced)"] = lr_balanced_pipe

    # 3. 앙상블 + 불균형 처리 + GridSearchCV: RandomForestClassifier
    rf_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "model",
                RandomForestClassifier(
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                ),
            ),
        ]
    )

    grid_search = GridSearchCV(
        estimator=rf_pipe,
        param_grid=grid,
        cv=cv,
        scoring="f1",
        n_jobs=1,
        refit=True,
    )
    grid_search.fit(X_train, y_train)

    best_rf_pipe: Pipeline = grid_search.best_estimator_
    rf_pred = best_rf_pipe.predict(X_test)
    rf_prob = best_rf_pipe.predict_proba(X_test)[:, 1]
    rf_metrics = _evaluate_binary_classifier(
        "RandomForest (GridSearchCV + Balanced)",
        y_test,
        rf_pred,
        rf_prob,
    )
    rf_metrics["best_params"] = dict(grid_search.best_params_)
    rf_metrics["best_cv_f1"] = float(grid_search.best_score_)
    model_results.append(rf_metrics)
    fitted_models["RandomForest (GridSearchCV + Balanced)"] = best_rf_pipe

    # 특징 중요도(Feature Importance) 추출
    feature_names = get_transformed_feature_names(best_rf_pipe.named_steps["preprocessor"])
    importances = best_rf_pipe.named_steps["model"].feature_importances_
    importance_df = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values(by="importance", ascending=False)
        .reset_index(drop=True)
    )

    total_combinations = 1
    for values in grid.values():
        total_combinations *= len(values)

    return {
        "metrics": model_results,
        "pipelines": fitted_models,
        "best_rf_params": dict(grid_search.best_params_),
        "best_rf_cv_f1": float(grid_search.best_score_),
        "grid_total_combinations": total_combinations,
        "feature_importance": importance_df,
    }
