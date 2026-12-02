"""데이터 로드, 파생 범주 생성, 누수 방지 전처리 파이프라인 및 데이터 분할 모듈."""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    RAW_FEATURE_COLS,
    REQUIRED_COLUMNS,
    TARGET_CLF,
    TARGET_REG,
    TEST_SIZE,
)


@dataclass
class DatasetSplit:
    """회귀와 분류가 동일한 Train/Test 분할을 공유하기 위한 데이터 컨테이너."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_reg_train: pd.Series
    y_reg_test: pd.Series
    y_clf_train: pd.Series
    y_clf_test: pd.Series


class AgeGroupFeatureAdder(BaseEstimator, TransformerMixin):
    """원본 CSV를 수정하지 않고 파이프라인 내부에서 age 기반 범주형 변수를 파생한다."""

    def fit(self, X: pd.DataFrame, y=None):
        """상태를 학습하지 않는 결정적 변환기이므로 self를 그대로 반환한다."""
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """입력 DataFrame의 복사본에 연령대(age_group) 범주형 컬럼을 추가한다."""
        df = X.copy()
        age_series = pd.to_numeric(df["age"], errors="coerce")
        bins = [-np.inf, 29, 39, 49, 59, np.inf]
        labels = ["20s", "30s", "40s", "50s", "60s+"]
        df["age_group"] = pd.cut(age_series, bins=bins, labels=labels).astype(object)
        df.loc[age_series.isna(), "age_group"] = np.nan
        return df


def load_finance_data(csv_path: Union[str, Path]) -> pd.DataFrame:
    """finance_data.csv를 로드하고 필수 컬럼 및 비어 있지 않음을 검증한다."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"데이터 파일을 찾을 수 없습니다: {path}. 먼저 'python data_gen.py'를 실행하세요."
        )

    df = pd.read_csv(path)
    if df.empty:
        raise ValueError("로드된 데이터프레임이 비어 있습니다.")

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"필수 컬럼이 누락되었습니다: {missing_cols}")

    return df


def split_dataset(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> DatasetSplit:
    """연체 여부(is_overdue) 기준 계층적(Stratified) 8:2 분할을 수행한다."""
    if not (0.0 < test_size < 1.0):
        raise ValueError(f"test_size는 0과 1 사이여야 합니다. 입력값: {test_size}")

    X = df[RAW_FEATURE_COLS].copy()
    y_reg = df[TARGET_REG].copy()
    y_clf = df[TARGET_CLF].astype(int).copy()

    stratify_target = y_clf if y_clf.nunique() >= 2 and y_clf.value_counts().min() >= 2 else None

    (
        X_train,
        X_test,
        y_reg_train,
        y_reg_test,
        y_clf_train,
        y_clf_test,
    ) = train_test_split(
        X,
        y_reg,
        y_clf,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_target,
    )

    return DatasetSplit(
        X_train=X_train.reset_index(drop=True),
        X_test=X_test.reset_index(drop=True),
        y_reg_train=y_reg_train.reset_index(drop=True),
        y_reg_test=y_reg_test.reset_index(drop=True),
        y_clf_train=y_clf_train.reset_index(drop=True),
        y_clf_test=y_clf_test.reset_index(drop=True),
    )


def build_preprocessor(
    numeric_features: List[str] = None,
    categorical_features: List[str] = None,
) -> Pipeline:
    """수치형(대치+스케일링)과 범주형(대치+원핫인코딩)을 통합한 전처리 Pipeline을 생성한다."""
    num_cols = list(numeric_features) if numeric_features is not None else list(NUMERIC_FEATURES)
    cat_cols = (
        list(categorical_features)
        if categorical_features is not None
        else list(CATEGORICAL_FEATURES)
    )

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols),
        ],
        remainder="drop",
    )

    preprocessing_pipeline = Pipeline(
        steps=[
            ("age_group_adder", AgeGroupFeatureAdder()),
            ("column_transformer", column_transformer),
        ]
    )
    return preprocessing_pipeline


def get_transformed_feature_names(fitted_preprocessor: Pipeline) -> List[str]:
    """학습된 전처리 파이프라인으로부터 최종 출력 피처 이름 목록을 추출한다."""
    col_transformer = fitted_preprocessor.named_steps["column_transformer"]
    raw_names = col_transformer.get_feature_names_out()
    cleaned_names: List[str] = []
    for name in raw_names:
        cleaned = name.replace("num__", "").replace("cat__", "")
        cleaned_names.append(cleaned)
    return cleaned_names
