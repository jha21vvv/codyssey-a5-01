"""연체 위험 예측(분류) 모델 학습, 불균형 처리, GridSearchCV 앙상블 최적화 모듈."""

# [1차]: 반환 딕셔너리와 리스트 타입 힌트를 위해 typing 모듈을 불러옵니다.
# [2차]: 함수의 입출력 구조를 명확히 적어 두기 위한 표기 도구입니다.
from typing import Dict, List

# [1차]: 수치 배열 처리를 위해 numpy를 불러옵니다.
# [2차]: 예측 확률과 배열 계산을 돕는 수학 도구입니다.
import numpy as np
# [1차]: 피처 중요도 정렬 DataFrame 생성을 위해 pandas를 불러옵니다.
# [2차]: 어떤 변수가 가장 중요한지 순위표를 만들기 위한 표 도구입니다.
import pandas as pd
# [1차]: 앙상블 분류 모델 RandomForestClassifier를 불러옵니다.
# [2차]: 결정나무 100그루가 다수결 투표로 연체 여부를 판정하는 집단지성 모델입니다.
from sklearn.ensemble import RandomForestClassifier
# [1차]: 선형 이진 분류 모델 LogisticRegression을 불러옵니다.
# [2차]: 고객 점수에 S자 곡선(시그모이드)을 씌워 연체 확률(0~1)을 뽑아내는 기본 분류기입니다.
from sklearn.linear_model import LogisticRegression
# [1차]: 이진 분류 5대 평가지표와 혼동 행렬 계산 함수를 불러옵니다.
# [2차]: 분류 모델이 연체자를 얼마나 잘 잡았는지 채점하는 종합 채점기 세트입니다.
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
# [1차]: 하이퍼파라미터 격자 탐색(GridSearchCV)과 불균형 비율 보존 교차검증(StratifiedKFold)을 불러옵니다.
# [2차]: 36가지 설정 조합 중 최강 설정을 5번의 공정한 모의고사로 자동 찾아 주는 코치입니다.
from sklearn.model_selection import GridSearchCV, StratifiedKFold
# [1차]: 전처리와 분류기를 하나로 묶어 CV 내부 누수를 차단하는 Pipeline을 불러옵니다.
# [2차]: 전처리 라인과 분류 모델을 밀봉 결합하는 도구입니다.
from sklearn.pipeline import Pipeline

# [1차]: config에서 교차검증 폴드 수, 시드, RandomForest 탐색 격자를 불러옵니다.
# [2차]: 공통 기준표에서 5-Fold 규칙, 시드 42, 36조합 후보표를 가져옵니다.
from src.config import CV_FOLDS, RANDOM_STATE, RF_PARAM_GRID
# [1차]: 전처리 파이프라인 빌더와 출력 피처명 추출 함수를 불러옵니다.
# [2차]: 전처리 공장과 변환 후 이름표 추출기를 연결합니다.
from src.data_pipeline import build_preprocessor, get_transformed_feature_names


# [1차]: 이진 분류 예측값(y_pred)과 양성 확률(y_prob)로부터 5대 지표와 혼동 행렬 딕셔너리를 생성합니다.
# [2차]: 분류 모델이 제출한 답안지를 채점해 정확도·정밀도·재현율·F1·AUC 성적표를 찍어 냅니다.
def _evaluate_binary_classifier(
    model_name: str,
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> Dict[str, object]:
    """이진 분류 모델의 주요 성능 지표와 혼동 행렬을 계산한다."""
    # [1차]: zero_division=0 옵션으로 분모가 0인 예외 상황에서도 안전하게 지표를 산출합니다.
    # [2차]: 연체 예측이 0건인 극단 상황에서도 오류 없이 깔끔한 성적표 상자를 만들어 돌려줍니다.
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


# [1차]: 기본 LR, 균형 가중치 LR, GridSearchCV 최적화 균형 RF 3종을 학습·평가하고 특징 중요도를 반환합니다.
# [2차]: 불균형 미처리 모델 vs 가중치 균형 모델 vs 36조합 최적화 앙상블 3팀을 공정하게 겨루게 합니다.
def train_and_evaluate_classification(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    param_grid: Dict[str, List] = None,
    cv_folds: int = CV_FOLDS,
) -> Dict[str, object]:
    """로지스틱 회귀(기본/가중치 균형)와 GridSearchCV 최적화 랜덤포레스트를 학습·평가한다."""
    # [1차]: param_grid 인자가 None이면 config의 기본 36조합 RF_PARAM_GRID를 사용합니다.
    # [2차]: 별도 탐색표가 없으면 미리 짜 둔 36조합 후보표를 사용합니다.
    grid = param_grid if param_grid is not None else RF_PARAM_GRID
    # [1차]: 각 폴드의 연체율(12%)을 동일하게 유지하는 StratifiedKFold 분할기를 생성합니다.
    # [2차]: 5번의 모의고사마다 연체 고객 비율이 똑같이 12%가 되도록 공정하게 조를 짭니다.
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)

    # [1차]: 모델별 평가 결과 리스트와 학습된 파이프라인 보관 딕셔너리를 초기화합니다.
    # [2차]: 성적표 목록과 훈련 완료 모델 보관함을 준비합니다.
    model_results: List[Dict[str, object]] = []
    fitted_models: Dict[str, Pipeline] = {}

    # 1. 불균형 미처리 대조군: LogisticRegression (Default)
    # [1차]: class_weight 미적용 기본 LogisticRegression 파이프라인을 구성합니다.
    # [2차]: 불균형 처리를 안 하면 어떤 함정에 빠지는지 보여 줄 대조군(기본 로지스틱 회귀)을 세팅합니다.
    lr_default_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )
    # [1차]: Train Set으로 학습한 뒤 Test Set의 이진 예측 및 연체(클래스 1) 확률을 추출합니다.
    # [2차]: 공부 데이터로 훈련한 뒤 시험지 고객별 연체 여부와 연체 확률(0~1)을 예측합니다.
    lr_default_pipe.fit(X_train, y_train)
    lr_default_pred = lr_default_pipe.predict(X_test)
    lr_default_prob = lr_default_pipe.predict_proba(X_test)[:, 1]
    # [1차]: 대조군 모델의 성적을 채점해 결과 리스트와 모델 보관함에 추가합니다.
    # [2차]: 첫 번째 선수의 성적표를 기록하고 모델을 보관합니다.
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
    # [1차]: 소수 클래스(연체)에 역빈도 가중치를 자동 부여하는 balanced LogisticRegression 파이프라인을 구성합니다.
    # [2차]: 연체 고객을 놓치면 약 7.3배 더 큰 벌점을 매기도록 가중치 균형 옵션을 켠 선수를 준비합니다.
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
    # [1차]: Train Set 학습 후 Test Set 이진 예측 및 양성 확률을 산출합니다.
    # [2차]: 균형 가중치로 훈련한 뒤 시험지 고객들의 연체 위험을 예측합니다.
    lr_balanced_pipe.fit(X_train, y_train)
    lr_balanced_pred = lr_balanced_pipe.predict(X_test)
    lr_balanced_prob = lr_balanced_pipe.predict_proba(X_test)[:, 1]
    # [1차]: 균형 로지스틱 회귀 성적을 채점해 결과 리스트에 추가합니다.
    # [2차]: 두 번째 선수의 성적표(Recall 대폭 상승!)를 기록합니다.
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
    # [1차]: class_weight='balanced'와 n_jobs=1(한글 경로 안전)이 적용된 RandomForest 파이프라인을 구성합니다.
    # [2차]: 결정나무 숲(RandomForest)에 균형 가중치를 켠 에이스 앙상블 팀을 준비합니다.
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

    # [1차]: F1-Score를 최적화 목표로 5-Fold Stratified GridSearchCV를 구성하고 우승 모델을 자동 재학습(refit=True)합니다.
    # [2차]: 36가지 세팅을 모두 5번씩 모의고사 쳐서 F1 점수가 제일 높은 최강 세팅을 자동으로 뽑아 재훈련합니다.
    grid_search = GridSearchCV(
        estimator=rf_pipe,
        param_grid=grid,
        cv=cv,
        scoring="f1",
        n_jobs=1,
        refit=True,
    )
    # [1차]: 오직 Train Set에서만 GridSearchCV 탐색 및 최종 refit을 수행합니다(Test 완전 격리).
    # [2차]: 시험지(Test)는 절대 보지 않고 공부용 8천 명 안에서만 최강 조합을 찾아냅니다.
    grid_search.fit(X_train, y_train)

    # [1차]: 최적 하이퍼파라미터로 재학습된 최고 성능 파이프라인(best_estimator_)을 꺼냅니다.
    # [2차]: 36개 후보 중 결승 우승을 차지한 최종 모델을 무대 위로 불러옵니다.
    best_rf_pipe: Pipeline = grid_search.best_estimator_
    # [1차]: 우승 모델로 Test Set의 최종 이진 예측값과 연체 확률을 계산합니다.
    # [2차]: 우승 모델이 숨겨 둔 2천 명 시험지를 풀어 연체 여부와 확률을 제출합니다.
    rf_pred = best_rf_pipe.predict(X_test)
    rf_prob = best_rf_pipe.predict_proba(X_test)[:, 1]
    # [1차]: 우승 모델의 Test 성적표에 최적 파라미터와 CV 최고 F1 점수를 함께 기록합니다.
    # [2차]: 우승 모델의 수능 성적표에 우승 세팅 정보와 모의고사 최고점을 메모해 둡니다.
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
    # [1차]: 전처리 파이프라인의 출력 피처명과 RandomForest의 Gini 중요도(feature_importances_)를 매핑·내림차순 정렬합니다.
    # [2차]: 모델이 연체를 판단할 때 어떤 변수를 가장 중요하게 참고했는지 1등부터 꼴찌까지 순위표를 만듭니다.
    feature_names = get_transformed_feature_names(best_rf_pipe.named_steps["preprocessor"])
    importances = best_rf_pipe.named_steps["model"].feature_importances_
    importance_df = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values(by="importance", ascending=False)
        .reset_index(drop=True)
    )

    # [1차]: 격자 탐색의 총 조합 수(각 파라미터 후보 개수의 곱)를 계산해 100조합 이하 준수 증명에 활용합니다.
    # [2차]: 실제로 몇 가지 세팅 조합을 시험해 봤는지 총 개수를 곱셈으로 집계합니다.
    total_combinations = 1
    for values in grid.values():
        total_combinations *= len(values)

    # [1차]: 3개 분류 모델 지표, 파이프라인, 최적 파라미터, CV F1, 조합 수, 중요도 표를 반환합니다.
    # [2차]: 분류 실험의 모든 성적표와 특징 중요도 순위표를 한 상자에 담아 돌려줍니다.
    return {
        "metrics": model_results,
        "pipelines": fitted_models,
        "best_rf_params": dict(grid_search.best_params_),
        "best_rf_cv_f1": float(grid_search.best_score_),
        "grid_total_combinations": total_combinations,
        "feature_importance": importance_df,
    }
