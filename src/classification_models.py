"""연체 위험 예측(분류) 모델 학습, 불균형 처리, GridSearchCV 앙상블 최적화 모듈."""

# [1차]: 반환 딕셔너리와 리스트 타입 힌트, 모델 크기 측정(pickle), 추론 시간 측정(time)을 불러옵니다.
# [2차]: 모델의 용량(KB)과 추론 속도(ms)를 실측해 운영 환경에 맞는 모델을 고르기 위한 계측 도구입니다.
import pickle
import time
from typing import Dict, List

# [1차]: 수치 배열 처리를 위해 numpy를 불러옵니다.
# [2차]: 예측 확률과 배열 계산을 돕는 수학 도구입니다.
import numpy as np
# [1차]: 피처 중요도 정렬 DataFrame 생성을 위해 pandas를 불러옵니다.
# [2차]: 어떤 변수가 가장 중요한지 순위표를 만들기 위한 표 도구입니다.
import pandas as pd
# [1차]: 앙상블 분류 모델 RandomForestClassifier와 단일 트리 대조군 DecisionTreeClassifier를 불러옵니다.
# [2차]: 결정나무 100그루(숲)와 혼자 판단하는 나무 1그루의 편향/분산 차이를 직접 비교하기 위해 불러옵니다.
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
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
# [1차]: 하이퍼파라미터 격자 탐색(GridSearchCV), 교차검증(cross_validate), 계층 분할(StratifiedKFold)을 불러옵니다.
# [2차]: 36가지 설정 탐색과 5-Fold 분산 측정을 공정하게 수행해 주는 코치 도구들입니다.
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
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

    # [1차]: 단일 결정나무 vs 앙상블(RandomForest)의 5-Fold CV 분산·과적합 격차를 실증 비교합니다.
    # [2차]: 나무 1그루 혼자 판단할 때와 100그루 숲이 투표할 때 성적 흔들림(분산)이 얼마나 줄어드는지 측정합니다.
    bias_variance_study = evaluate_ensemble_variance_reduction(
        X_train=X_train,
        y_train=y_train,
        best_rf_params=dict(grid_search.best_params_),
        cv_folds=cv_folds,
    )

    # [1차]: 시중은행 비용 행렬(미탐 FN=500만 원, 오탐 FP=50만 원) 기준으로 최적 분류 임계값을 탐색합니다.
    # [2차]: 연체자를 놓치는 손실(500만 원)이 정상 고객 거절 손실(50만 원)의 10배일 때 가장 돈을 덜 잃는 커트라인을 찾습니다.
    cost_threshold_analysis = optimize_cost_based_threshold(
        y_true=y_test,
        y_prob=rf_prob,
        cost_fn=500.0,
        cost_fp=50.0,
    )

    # [1차]: 3개 분류 모델 지표, 파이프라인, 최적 파라미터, CV F1, 조합 수, 중요도 표, 분산 실증, 비용 임계값 결과를 반환합니다.
    # [2차]: 분류 실험의 모든 성적표와 앙상블 분산 감소 실증, 비용 기반 임계값 분석 결과를 한 상자에 담아 돌려줍니다.
    return {
        "metrics": model_results,
        "pipelines": fitted_models,
        "best_rf_params": dict(grid_search.best_params_),
        "best_rf_cv_f1": float(grid_search.best_score_),
        "grid_total_combinations": total_combinations,
        "feature_importance": importance_df,
        "bias_variance_study": bias_variance_study,
        "cost_threshold_analysis": cost_threshold_analysis,
    }


# [1차]: 단일 DecisionTree와 앙상블 RandomForest의 5-Fold CV F1/AUC 평균·표준편차 및 Train-Val 과적합 격차를 실증 비교합니다.
# [2차]: 나무 1그루(높은 분산)와 100그루 숲(배깅 앙상블)을 같은 모의고사 5번에 출전시켜 성적 흔들림 감소를 숫자로 증명합니다.
def evaluate_ensemble_variance_reduction(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    best_rf_params: Dict[str, object],
    cv_folds: int = CV_FOLDS,
) -> Dict[str, object]:
    """단일 결정나무 대비 RandomForest 앙상블의 CV 분산 감소 및 일반화 개선을 실증한다."""
    # [1차]: 동일한 5-Fold Stratified 분할기를 사용해 두 모델을 공정한 조건으로 비교합니다.
    # [2차]: 두 선수가 완전히 똑같은 5개 모의고사 시험지로 실력을 겨루도록 분할기를 맞춥니다.
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)

    # [1차]: 단일 결정나무(DecisionTreeClassifier) 파이프라인을 구성합니다.
    # [2차]: 혼자서 끝까지 가지를 뻗는 나무 1그루 대조군 선수를 세팅합니다.
    single_tree_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "model",
                DecisionTreeClassifier(
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    # [1차]: GridSearchCV에서 찾은 model__* 최적 하이퍼파라미터를 추출해 RandomForest에 적용합니다.
    # [2차]: 결승 우승 세팅을 그대로 입힌 100그루 숲(RandomForest) 선수를 세팅합니다.
    rf_kwargs = {
        k.replace("model__", ""): v
        for k, v in best_rf_params.items()
        if k.startswith("model__")
    }
    rf_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "model",
                RandomForestClassifier(
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                    **rf_kwargs,
                ),
            ),
        ]
    )

    # [1차]: return_train_score=True로 Train과 Validation의 F1 및 ROC-AUC를 동시 측정합니다.
    # [2차]: 연습문제(Train) 점수와 모의고사(Val) 점수를 함께 재어 암기(과적합) 정도와 흔들림(표준편차)을 확인합니다.
    dt_cv = cross_validate(
        single_tree_pipe,
        X_train,
        y_train,
        cv=cv,
        scoring={"f1": "f1", "roc_auc": "roc_auc"},
        return_train_score=True,
        n_jobs=1,
    )
    rf_cv = cross_validate(
        rf_pipe,
        X_train,
        y_train,
        cv=cv,
        scoring={"f1": "f1", "roc_auc": "roc_auc"},
        return_train_score=True,
        n_jobs=1,
    )

    # [1차]: 각 모델의 CV 평균, 표준편차(Std), Train-Val F1 격차(과적합 지표)를 산출합니다.
    # [2차]: 평균 성적, 5번 시험의 흔들림 폭(Std), 연습과 실전의 괴리(Gap)를 깔끔히 정리합니다.
    dt_f1_std = float(np.std(dt_cv["test_f1"]))
    rf_f1_std = float(np.std(rf_cv["test_f1"]))
    dt_auc_std = float(np.std(dt_cv["test_roc_auc"]))
    rf_auc_std = float(np.std(rf_cv["test_roc_auc"]))
    dt_gap = float(np.mean(dt_cv["train_f1"]) - np.mean(dt_cv["test_f1"]))
    rf_gap = float(np.mean(rf_cv["train_f1"]) - np.mean(rf_cv["test_f1"]))

    return {
        "single_tree": {
            "train_f1_mean": round(float(np.mean(dt_cv["train_f1"])), 4),
            "cv_f1_mean": round(float(np.mean(dt_cv["test_f1"])), 4),
            "cv_f1_std": round(dt_f1_std, 4),
            "cv_auc_mean": round(float(np.mean(dt_cv["test_roc_auc"])), 4),
            "cv_auc_std": round(dt_auc_std, 4),
            "train_val_f1_gap": round(dt_gap, 4),
        },
        "random_forest": {
            "train_f1_mean": round(float(np.mean(rf_cv["train_f1"])), 4),
            "cv_f1_mean": round(float(np.mean(rf_cv["test_f1"])), 4),
            "cv_f1_std": round(rf_f1_std, 4),
            "cv_auc_mean": round(float(np.mean(rf_cv["test_roc_auc"])), 4),
            "cv_auc_std": round(rf_auc_std, 4),
            "train_val_f1_gap": round(rf_gap, 4),
        },
        "cv_f1_std_change_pct": round(((rf_f1_std - dt_f1_std) / dt_f1_std) * 100.0, 1)
        if dt_f1_std > 0
        else 0.0,
        "cv_auc_std_change_pct": round(((rf_auc_std - dt_auc_std) / dt_auc_std) * 100.0, 1)
        if dt_auc_std > 0
        else 0.0,
        "overfitting_gap_reduction": round(dt_gap - rf_gap, 4),
    }


# [1차]: 비용 행렬(cost_fn, cost_fp) 기반으로 임계값 0.05~0.95를 탐색해 최소 예상 손실 임계값을 산출합니다.
# [2차]: 커트라인을 5%부터 95%까지 1%씩 옮겨 보며 은행의 총 예상 손실 금액(만원)이 최소가 되는 황금 지점을 찾습니다.
def optimize_cost_based_threshold(
    y_true: pd.Series,
    y_prob: np.ndarray,
    cost_fn: float = 500.0,
    cost_fp: float = 50.0,
) -> Dict[str, object]:
    """비즈니스 비용 행렬(FN 부도 손실 vs FP 기회 손실) 기반 최적 분류 임계값을 탐색한다."""
    # [1차]: 0.05부터 0.95까지 0.01 간격으로 91개의 후보 임계값 배열을 생성합니다.
    # [2차]: 커트라인 후보 91개를 촘촘하게 나열해 전수 시뮬레이션을 준비합니다.
    thresholds = np.round(np.arange(0.05, 0.96, 0.01), 2)
    sweep_records: List[Dict[str, float]] = []

    # [1차]: 각 임계값에서 혼동 행렬(TN, FP, FN, TP)과 총 비즈니스 비용(FN*C_FN + FP*C_FP)을 계산합니다.
    # [2차]: 커트라인마다 놓친 연체자 수(FN) x 500만 원 + 거절한 정상 고객 수(FP) x 50만 원을 합산합니다.
    for t in thresholds:
        y_pred_t = (y_prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred_t, labels=[0, 1]).ravel()
        total_cost = float(fn * cost_fn + fp * cost_fp)
        sweep_records.append(
            {
                "threshold": float(t),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
                "precision": round(float(precision_score(y_true, y_pred_t, zero_division=0)), 4),
                "recall": round(float(recall_score(y_true, y_pred_t, zero_division=0)), 4),
                "f1_score": round(float(f1_score(y_true, y_pred_t, zero_division=0)), 4),
                "total_cost": round(total_cost, 1),
            }
        )

    # [1차]: 총 예상 손실(total_cost)이 가장 작은 최적 임계값 레코드와 기본 임계값(0.50) 레코드를 추출합니다.
    # [2차]: 은행 손실이 가장 적었던 '황금 커트라인'과 기본 50% 커트라인의 성적을 나란히 꺼냅니다.
    best_record = min(sweep_records, key=lambda r: r["total_cost"])
    default_record = next(r for r in sweep_records if abs(r["threshold"] - 0.50) < 1e-6)

    # [1차]: 베이즈 결정 이론상 이론적 최적 임계값 t* = C_FP / (C_FP + C_FN)과 비용 절감액을 계산합니다.
    # [2차]: 수학 공식으로 구한 이론 커트라인과, 실제 커트라인 조정으로 아낀 돈(만원 및 %)을 계산합니다.
    theoretical_threshold = round(cost_fp / (cost_fp + cost_fn), 4)
    cost_savings = round(default_record["total_cost"] - best_record["total_cost"], 1)
    cost_savings_pct = (
        round((cost_savings / default_record["total_cost"]) * 100.0, 2)
        if default_record["total_cost"] > 0
        else 0.0
    )

    return {
        "cost_matrix": {
            "cost_fn_unit_krw_10k": cost_fn,
            "cost_fp_unit_krw_10k": cost_fp,
            "cost_ratio_fn_to_fp": round(cost_fn / cost_fp, 2),
        },
        "theoretical_bayes_threshold": theoretical_threshold,
        "default_threshold_0_50": default_record,
        "optimal_cost_threshold": best_record,
        "cost_savings_krw_10k": cost_savings,
        "cost_savings_pct": cost_savings_pct,
        "sweep": sweep_records,
    }


# [1차]: 각 분류 모델의 추론 대기시간(배치/단건 ms)과 직렬화 용량(KB)을 실측하고, 서비스 우선순위(speed/accuracy/balanced)별 최적 모델을 선택합니다.
# [2차]: 모든 모델의 달리기 속도(ms)와 몸무게(KB)를 직접 잰 뒤, '속도 최우선' vs '정확도 최우선' 서비스 상황에 딱 맞는 선수를 자동 선발합니다.
def benchmark_and_select_model(
    fitted_models: Dict[str, object],
    metrics_list: List[Dict[str, object]],
    X_test: pd.DataFrame,
    service_priority: str = "balanced",
    max_latency_ms_per_req: float = 10.0,
) -> Dict[str, object]:
    """운영 제약(추론 대기시간·모델 리소스)을 실측하고 서비스 우선순위별 권장 모델을 결정한다."""
    # [1차]: 모델명 기준으로 기존 성능 지표(F1, Recall, AUC)를 빠르게 조회할 딕셔너리를 구성합니다.
    # [2차]: 모델 이름으로 F1·AUC 성적을 바로 찾아볼 수 있는 색인표를 만듭니다.
    metric_by_name = {str(m["model_name"]): m for m in metrics_list}
    benchmarks: List[Dict[str, object]] = []

    # [1차]: 각 모델에 대해 Test 전체 배치 추론 시간, 단건 평균 대기시간(ms/req), pickle 직렬화 크기(KB)를 측정합니다.
    # [2차]: 모델 하나씩 시험지 2,000건을 푸는 시간과 파일 크기를 스톱워치와 저울로 측정합니다.
    n_samples = max(len(X_test), 1)
    for model_name, model_obj in fitted_models.items():
        t0 = time.perf_counter()
        _ = model_obj.predict_proba(X_test)
        batch_ms = (time.perf_counter() - t0) * 1000.0
        per_req_ms = batch_ms / float(n_samples)
        model_size_kb = len(pickle.dumps(model_obj)) / 1024.0
        m = metric_by_name[model_name]

        benchmarks.append(
            {
                "model_name": model_name,
                "f1_score": round(float(m["f1_score"]), 4),
                "recall": round(float(m["recall"]), 4),
                "roc_auc": round(float(m["roc_auc"]), 4),
                "batch_latency_ms": round(batch_ms, 2),
                "latency_ms_per_req": round(per_req_ms, 4),
                "model_size_kb": round(model_size_kb, 1),
            }
        )

    # [1차]: 서비스 우선순위별 명시적 의사결정 규칙으로 권장 모델을 선정합니다(불균형 안전선 recall>=0.70 우선).
    # [2차]: '초저지연 속도 우선', '정확도/F1 최우선', 'SLA 균형' 세 가지 운영 상황에 맞춰 추천 모델을 확정합니다.
    recall_safe = [b for b in benchmarks if b["recall"] >= 0.70] or benchmarks
    eligible_for_sla = [
        b for b in recall_safe if b["latency_ms_per_req"] <= max_latency_ms_per_req
    ] or recall_safe

    selected_by_priority = {
        "speed_first": min(recall_safe, key=lambda b: (b["latency_ms_per_req"], b["model_size_kb"]))["model_name"],
        "accuracy_first": max(recall_safe, key=lambda b: (b["f1_score"], b["roc_auc"]))["model_name"],
        "balanced_sla": max(eligible_for_sla, key=lambda b: (b["f1_score"], -b["latency_ms_per_req"]))["model_name"],
    }

    priority_key_map = {
        "speed": "speed_first",
        "accuracy": "accuracy_first",
        "balanced": "balanced_sla",
    }
    chosen_key = priority_key_map.get(service_priority, "balanced_sla")

    return {
        "active_service_priority": service_priority,
        "sla_max_latency_ms_per_req": max_latency_ms_per_req,
        "recommended_model": selected_by_priority[chosen_key],
        "selected_by_priority": selected_by_priority,
        "benchmarks": benchmarks,
    }
