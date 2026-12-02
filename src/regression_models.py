"""신용 점수 예측(회귀) 모델 학습, Alpha별 규제 계수 추적 및 성능 평가 모듈."""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline

from src.config import ALPHA_GRID, CV_FOLDS, RANDOM_STATE, RAW_FEATURE_COLS
from src.data_pipeline import build_preprocessor, get_transformed_feature_names


def _evaluate_regression_predictions(
    y_true: pd.Series,
    y_pred_raw: np.ndarray,
) -> Dict[str, float]:
    """예측 신용 점수를 0~1000 범위로 보정한 뒤 RMSE, MAE, R²를 계산한다."""
    y_pred = np.clip(y_pred_raw, 0.0, 1000.0)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {"rmse": rmse, "mae": mae, "r2": r2}


def compute_alpha_coefficient_paths(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    alphas: List[float] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Ridge와 Lasso 각각에 대해 Alpha 값 변화별 회귀 계수 변화 테이블을 생성한다."""
    alpha_list = list(alphas) if alphas is not None else list(ALPHA_GRID)
    ridge_rows: List[Dict[str, float]] = []
    lasso_rows: List[Dict[str, float]] = []

    for alpha in alpha_list:
        ridge_pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", Ridge(alpha=alpha, random_state=RANDOM_STATE)),
            ]
        )
        ridge_pipe.fit(X_train, y_train)
        feature_names = get_transformed_feature_names(ridge_pipe.named_steps["preprocessor"])
        ridge_coefs = dict(zip(feature_names, ridge_pipe.named_steps["model"].coef_))
        ridge_row = {"alpha": float(alpha)}
        for feat in RAW_FEATURE_COLS:
            ridge_row[feat] = float(ridge_coefs[feat])
        ridge_rows.append(ridge_row)

        lasso_pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", Lasso(alpha=alpha, max_iter=10000, random_state=RANDOM_STATE)),
            ]
        )
        lasso_pipe.fit(X_train, y_train)
        lasso_coefs = dict(zip(feature_names, lasso_pipe.named_steps["model"].coef_))
        lasso_row = {"alpha": float(alpha)}
        for feat in RAW_FEATURE_COLS:
            lasso_row[feat] = float(lasso_coefs[feat])
        lasso_rows.append(lasso_row)

    ridge_df = pd.DataFrame(ridge_rows).set_index("alpha")
    lasso_df = pd.DataFrame(lasso_rows).set_index("alpha")
    return ridge_df, lasso_df


def train_and_evaluate_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    alphas: List[float] = None,
) -> Dict[str, object]:
    """LinearRegression, Ridge, Lasso 회귀 모델을 5-Fold CV 및 Test Set으로 평가한다."""
    alpha_list = list(alphas) if alphas is not None else list(ALPHA_GRID)
    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    candidate_models = {
        "LinearRegression": LinearRegression(),
        "Ridge (alpha=1.0)": Ridge(alpha=1.0, random_state=RANDOM_STATE),
        "Lasso (alpha=1.0)": Lasso(alpha=1.0, max_iter=10000, random_state=RANDOM_STATE),
    }

    results: List[Dict[str, object]] = []
    fitted_pipelines: Dict[str, Pipeline] = {}

    for model_name, estimator in candidate_models.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", estimator),
            ]
        )

        cv_scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring={
                "rmse": "neg_root_mean_squared_error",
                "mae": "neg_mean_absolute_error",
                "r2": "r2",
            },
            n_jobs=1,
        )

        pipe.fit(X_train, y_train)
        y_pred_raw = pipe.predict(X_test)
        test_metrics = _evaluate_regression_predictions(y_test, y_pred_raw)

        results.append(
            {
                "model_name": model_name,
                "cv_rmse": float(-np.mean(cv_scores["test_rmse"])),
                "cv_mae": float(-np.mean(cv_scores["test_mae"])),
                "cv_r2": float(np.mean(cv_scores["test_r2"])),
                "test_rmse": test_metrics["rmse"],
                "test_mae": test_metrics["mae"],
                "test_r2": test_metrics["r2"],
                "pred_min": float(np.clip(y_pred_raw, 0.0, 1000.0).min()),
                "pred_max": float(np.clip(y_pred_raw, 0.0, 1000.0).max()),
            }
        )
        fitted_pipelines[model_name] = pipe

    ridge_path_df, lasso_path_df = compute_alpha_coefficient_paths(
        X_train, y_train, alphas=alpha_list
    )

    return {
        "metrics": results,
        "pipelines": fitted_pipelines,
        "ridge_alpha_paths": ridge_path_df,
        "lasso_alpha_paths": lasso_path_df,
    }
