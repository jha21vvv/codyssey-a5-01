"""신용 점수 예측(회귀) 모델 학습, Alpha별 규제 계수 추적 및 성능 평가 모듈."""

# [1차]: 반환 구조의 타입 명확성을 위해 Dict, List, Tuple을 불러옵니다.
# [2차]: 함수가 돌려주는 결과 꾸러미의 형태를 미리 표시해 두기 위한 도구입니다.
from typing import Dict, List, Tuple

# [1차]: 예측값 범위 보정(clip), 평균, 제곱근(sqrt) 계산을 위해 numpy를 불러옵니다.
# [2차]: 오차 제곱근과 점수 울타리 처리를 빠르게 해 주는 계산기입니다.
import numpy as np
# [1차]: Alpha별 계수 변화 테이블을 DataFrame으로 구성하기 위해 pandas를 불러옵니다.
# [2차]: 규제 강도별 계수 변화를 깔끔한 엑셀 표로 정리할 도구입니다.
import pandas as pd
# [1차]: 선형 회귀(LinearRegression), L2 규제(Ridge), L1 규제(Lasso) 모델을 불러옵니다.
# [2차]: 기본 직선 예측기와 두 가지 과적합 방지 안전벨트(Ridge·Lasso) 모델을 꺼냅니다.
from sklearn.linear_model import Lasso, LinearRegression, Ridge
# [1차]: 회귀 3대 평가지표(MAE, MSE, R²) 계산 함수를 불러옵니다.
# [2차]: 신용 점수 예측이 실제 점수와 얼마나 가까운지 채점하는 3가지 자(눈금)입니다.
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
# [1차]: 5-Fold 교차 검증을 위한 KFold와 다중 지표 cross_validate를 불러옵니다.
# [2차]: 문제집을 5번 나누어 모의고사를 치르고 평균 점수를 매기는 시험 감독관입니다.
from sklearn.model_selection import KFold, cross_validate
# [1차]: 전처리와 회귀 모델을 단일 객체로 묶어 CV 내부 누수를 차단할 Pipeline을 불러옵니다.
# [2차]: 전처리 컨베이어와 회귀 계산기를 한 몸으로 용접하는 도구입니다.
from sklearn.pipeline import Pipeline

# [1차]: config에서 ALPHA_GRID, CV_FOLDS, RANDOM_STATE, RAW_FEATURE_COLS를 불러옵니다.
# [2차]: 공통 기준표에서 5단계 Alpha 목록과 고정 시드 42를 가져옵니다.
from src.config import ALPHA_GRID, CV_FOLDS, RANDOM_STATE, RAW_FEATURE_COLS
# [1차]: 전처리 파이프라인 생성기와 출력 피처명 추출 헬퍼를 불러옵니다.
# [2차]: 전처리 공장과 이름표 추출기를 연결합니다.
from src.data_pipeline import build_preprocessor, get_transformed_feature_names


# [1차]: 예측값을 0~1000 구간으로 clip한 뒤 RMSE, MAE, R² 딕셔너리를 계산해 반환합니다.
# [2차]: 모델이 낸 신용 점수가 0~1000점 밖으로 튀지 않게 울타리를 친 뒤 3가지 오차 성적을 매깁니다.
def _evaluate_regression_predictions(
    y_true: pd.Series,
    y_pred_raw: np.ndarray,
) -> Dict[str, float]:
    """예측 신용 점수를 0~1000 범위로 보정한 뒤 RMSE, MAE, R²를 계산한다."""
    # [1차]: 예측 신용 점수가 도메인 유효 범위 [0.0, 1000.0] 안에 머물도록 보정합니다.
    # [2차]: 마이너스 점수나 1,000점 초과 점수가 나오지 않게 0~1000 울타리에 맞춥니다.
    y_pred = np.clip(y_pred_raw, 0.0, 1000.0)
    # [1차]: 평균제곱오차(MSE)에 제곱근을 씌워 원래 점수 단위와 같은 RMSE를 계산합니다.
    # [2차]: 큰 오차에 더 큰 벌점을 주는 대표 오차 지표(평균 몇 점 틀렸는지)를 구합니다.
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    # [1차]: 실제값과 예측값 차이의 절댓값 평균인 MAE를 계산합니다.
    # [2차]: 단순 평균으로 몇 점 정도 빗나갔는지 직관적인 오차를 계산합니다.
    mae = float(mean_absolute_error(y_true, y_pred))
    # [1차]: 모델이 실제 신용 점수 분산의 몇 %를 설명하는지 결정계수 R²를 계산합니다.
    # [2차]: 1.0에 가까울수록 완벽한 설명력 성적표(R²)를 계산합니다.
    r2 = float(r2_score(y_true, y_pred))
    # [1차]: 3개 회귀 지표를 딕셔너리로 묶어 반환합니다.
    # [2차]: RMSE·MAE·R² 세 가지 점수를 성적표 상자에 담아 돌려줍니다.
    return {"rmse": rmse, "mae": mae, "r2": r2}


# [1차]: ALPHA_GRID([0.01, 0.1, 1, 10, 100])마다 Ridge와 Lasso를 학습해 6개 원시 피처의 계수 변화 DataFrame을 반환합니다.
# [2차]: 벌금(Alpha)을 약하게부터 강하게까지 5단계로 올리며 각 변수의 가중치가 어떻게 줄어드는지 기록장을 만듭니다.
def compute_alpha_coefficient_paths(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    alphas: List[float] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Ridge와 Lasso 각각에 대해 Alpha 값 변화별 회귀 계수 변화 테이블을 생성한다."""
    # [1차]: alphas가 None이면 기본 ALPHA_GRID를 복사 사용합니다.
    # [2차]: 따로 Alpha 목록을 안 주면 과제 필수 5단계(0.01~100)를 사용합니다.
    alpha_list = list(alphas) if alphas is not None else list(ALPHA_GRID)
    # [1차]: 각 alpha별 Ridge와 Lasso 계수 행을 누적할 리스트를 초기화합니다.
    # [2차]: Ridge 기록장과 Lasso 기록장의 빈 페이지를 준비합니다.
    ridge_rows: List[Dict[str, float]] = []
    lasso_rows: List[Dict[str, float]] = []

    # [1차]: 각 alpha 후보에 대해 독립적인 Pipeline을 학습하고 6개 핵심 피처 계수를 추출합니다.
    # [2차]: 5단계 벌금마다 모델을 새로 훈련시켜 각 변수의 영향력 숫자를 받아 적습니다.
    for alpha in alpha_list:
        # [1차]: 전처리 + Ridge(L2 규제) 파이프라인을 조립하고 Train Set으로 학습합니다.
        # [2차]: L2 안전벨트(Ridge)를 현재 강도(alpha)로 채워 학습시킵니다.
        ridge_pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", Ridge(alpha=alpha, random_state=RANDOM_STATE)),
            ]
        )
        ridge_pipe.fit(X_train, y_train)
        # [1차]: 전처리 후 피처명과 학습된 Ridge 회귀 계수(coef_)를 딕셔너리로 매핑합니다.
        # [2차]: 각 피처 이름표 옆에 Ridge가 부여한 가중치 숫자를 짝지어 둡니다.
        feature_names = get_transformed_feature_names(ridge_pipe.named_steps["preprocessor"])
        ridge_coefs = dict(zip(feature_names, ridge_pipe.named_steps["model"].coef_))
        # [1차]: 현재 alpha와 6개 핵심 피처 계수를 한 행으로 저장합니다.
        # [2차]: Ridge 기록장에 이번 단계 결과를 한 줄 추가합니다.
        ridge_row = {"alpha": float(alpha)}
        for feat in RAW_FEATURE_COLS:
            ridge_row[feat] = float(ridge_coefs[feat])
        ridge_rows.append(ridge_row)

        # [1차]: 전처리 + Lasso(L1 규제, max_iter=10000 수렴 보장) 파이프라인을 학습합니다.
        # [2차]: 이번에는 L1 안전벨트(Lasso)를 같은 강도(alpha)로 채워 학습시킵니다.
        lasso_pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", Lasso(alpha=alpha, max_iter=10000, random_state=RANDOM_STATE)),
            ]
        )
        lasso_pipe.fit(X_train, y_train)
        # [1차]: 학습된 Lasso 계수를 피처명과 매핑하여 6개 핵심 피처 계수를 기록합니다.
        # [2차]: Lasso가 어떤 잡음 변수를 0으로 꺼버렸는지 기록장에 한 줄 추가합니다.
        lasso_coefs = dict(zip(feature_names, lasso_pipe.named_steps["model"].coef_))
        lasso_row = {"alpha": float(alpha)}
        for feat in RAW_FEATURE_COLS:
            lasso_row[feat] = float(lasso_coefs[feat])
        lasso_rows.append(lasso_row)

    # [1차]: 리스트를 alpha 인덱스 기반 DataFrame으로 변환해 튜플로 반환합니다.
    # [2차]: 그래프 그리기 좋게 Alpha를 행 제목으로 세운 두 장의 표를 돌려줍니다.
    ridge_df = pd.DataFrame(ridge_rows).set_index("alpha")
    lasso_df = pd.DataFrame(lasso_rows).set_index("alpha")
    return ridge_df, lasso_df


# [1차]: LinearRegression, Ridge, Lasso 3개 모델을 5-Fold CV와 Test Set으로 평가하고 Alpha 경로까지 반환합니다.
# [2차]: 세 회귀 선수를 5번의 모의고사(CV)와 최종 수능(Test)에 출전시켜 종합 성적표를 완성합니다.
def train_and_evaluate_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    alphas: List[float] = None,
) -> Dict[str, object]:
    """LinearRegression, Ridge, Lasso 회귀 모델을 5-Fold CV 및 Test Set으로 평가한다."""
    # [1차]: 사용할 Alpha 후보 리스트를 확정합니다.
    # [2차]: 규제 강도 실험 눈금을 확정합니다.
    alpha_list = list(alphas) if alphas is not None else list(ALPHA_GRID)
    # [1차]: 시드 42 고정 5-Fold 교차 검증 분할기를 생성합니다.
    # [2차]: 공부용 8천 명을 5개 조로 공정하게 섞어 나누는 분할기를 준비합니다.
    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    # [1차]: 비교 대상 회귀 모델 3종(기본 선형, Ridge, Lasso)을 딕셔너리로 정의합니다.
    # [2차]: 출전할 회귀 선수 3명의 명단을 작성합니다.
    candidate_models = {
        "LinearRegression": LinearRegression(),
        "Ridge (alpha=1.0)": Ridge(alpha=1.0, random_state=RANDOM_STATE),
        "Lasso (alpha=1.0)": Lasso(alpha=1.0, max_iter=10000, random_state=RANDOM_STATE),
    }

    # [1차]: 모델별 지표 리스트와 학습된 파이프라인 딕셔너리를 초기화합니다.
    # [2차]: 성적표 목록과 훈련 완료된 모델 보관함을 비워 둡니다.
    results: List[Dict[str, object]] = []
    fitted_pipelines: Dict[str, Pipeline] = {}

    # [1차]: 각 후보 모델마다 독립 Pipeline을 구성해 CV 평가 후 전체 Train 재학습 및 Test 평가를 수행합니다.
    # [2차]: 선수 한 명씩 모의고사 5번을 치르고, 전체 공부 데이터로 최종 훈련한 뒤 수능(Test)을 봅니다.
    for model_name, estimator in candidate_models.items():
        # [1차]: 전처리와 회귀 추정기를 하나의 Pipeline으로 결합합니다.
        # [2차]: 각 선수 전용 전처리 컨베이어를 연결합니다.
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", estimator),
            ]
        )

        # [1차]: n_jobs=1(Windows 한글 경로 안전)으로 5-Fold CV의 RMSE, MAE, R²를 동시 산출합니다.
        # [2차]: 5번의 모의고사 성적을 안전하게 단일 프로세스로 채점합니다.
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

        # [1차]: 전체 Train Set으로 최종 파이프라인을 학습하고 Test Set 예측값을 생성합니다.
        # [2차]: 8천 명 전체로 실력을 다진 뒤 숨겨 둔 2천 명 시험지를 풉니다.
        pipe.fit(X_train, y_train)
        y_pred_raw = pipe.predict(X_test)
        # [1차]: Test 예측값을 0~1000 범위로 보정해 RMSE, MAE, R²를 계산합니다.
        # [2차]: 수능 답안지를 채점해 최종 점수를 구합니다.
        test_metrics = _evaluate_regression_predictions(y_test, y_pred_raw)

        # [1차]: Scikit-learn의 음수 오차 부호(-)를 양수로 복원해 CV 및 Test 지표를 기록합니다.
        # [2차]: 모의고사 평균 점수와 최종 수능 점수를 한 줄의 성적표로 정리합니다.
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
        # [1차]: 학습 완료된 파이프라인을 딕셔너리에 보관합니다.
        # [2차]: 훈련이 끝난 선수를 보관함에 저장합니다.
        fitted_pipelines[model_name] = pipe

    # [1차]: 시각화용 Ridge/Lasso Alpha별 계수 변화 테이블을 생성합니다.
    # [2차]: 벌금 강도별 가중치 변화 그래프에 쓸 두 장의 기록표를 만듭니다.
    ridge_path_df, lasso_path_df = compute_alpha_coefficient_paths(
        X_train, y_train, alphas=alpha_list
    )

    # [1차]: 회귀 지표, 학습 파이프라인, Ridge/Lasso Alpha 경로를 종합 딕셔너리로 반환합니다.
    # [2차]: 회귀 실험의 모든 성적표와 그래프 재료를 한 상자에 담아 돌려줍니다.
    return {
        "metrics": results,
        "pipelines": fitted_pipelines,
        "ridge_alpha_paths": ridge_path_df,
        "lasso_alpha_paths": lasso_path_df,
    }
