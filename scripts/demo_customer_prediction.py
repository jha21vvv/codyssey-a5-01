"""시연용 단일 고객 X-Ray 예측 해부 스크립트 (규칙·회귀·로지스틱·랜덤포레스트·실제정답·What-If)."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Lasso, LogisticRegression, Ridge
from sklearn.pipeline import Pipeline

from src.baseline import RuleBasedCreditBaseline
from src.config import DEFAULT_DATA_PATH, RANDOM_STATE, RAW_FEATURE_COLS, TEST_SIZE
from src.data_pipeline import (
    build_preprocessor,
    get_transformed_feature_names,
    load_finance_data,
    split_dataset,
)


def _configure_utf8() -> None:
    """Windows 콘솔 한글 출력을 UTF-8로 설정한다."""
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass


def _train_demo_models(dataset):
    """시연용 모델 5종(베이스라인, Ridge, Lasso, LR Default/Balanced, 최적 RF)을 학습한다."""
    baseline = RuleBasedCreditBaseline(decision_threshold=2)

    ridge_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", Ridge(alpha=1.0, random_state=RANDOM_STATE)),
        ]
    ).fit(dataset.X_train, dataset.y_reg_train)

    lasso_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", Lasso(alpha=1.0, max_iter=10000, random_state=RANDOM_STATE)),
        ]
    ).fit(dataset.X_train, dataset.y_reg_train)

    lr_default_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]
    ).fit(dataset.X_train, dataset.y_clf_train)

    lr_balanced_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "model",
                LogisticRegression(
                    class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE
                ),
            ),
        ]
    ).fit(dataset.X_train, dataset.y_clf_train)

    # GridSearchCV 최적 하이퍼파라미터 적용 RandomForest
    rf_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=100,
                    max_depth=None,
                    min_samples_split=10,
                    min_samples_leaf=3,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                ),
            ),
        ]
    ).fit(dataset.X_train, dataset.y_clf_train)

    return baseline, ridge_pipe, lasso_pipe, lr_default_pipe, lr_balanced_pipe, rf_pipe


def _pick_customer_index(dataset, baseline, lr_default_pipe, rf_pipe, case: str, index: int) -> int:
    """시연 목적에 맞는 테스트 고객 인덱스를 선택한다."""
    if index is not None:
        if not (0 <= index < len(dataset.X_test)):
            raise ValueError(f"--index는 0~{len(dataset.X_test) - 1} 범위여야 합니다.")
        return index

    if case == "normal":
        return int(dataset.y_clf_test[dataset.y_clf_test == 0].index[0])

    if case == "overdue":
        # 실제 연체자 중 Default LR은 놓쳤지만 RF/Balanced는 잡아낸 극적인 고객 우선 탐색
        lr_def_preds = lr_default_pipe.predict(dataset.X_test)
        rf_probs = rf_pipe.predict_proba(dataset.X_test)[:, 1]
        for idx in range(len(dataset.X_test)):
            if (
                int(dataset.y_clf_test.iloc[idx]) == 1
                and int(lr_def_preds[idx]) == 0
                and rf_probs[idx] >= 0.50
            ):
                return idx
        return int(dataset.y_clf_test[dataset.y_clf_test == 1].index[0])

    # case == "boundary": 비용 최적 임계값(0.16~0.50) 보류 구간에 걸린 실제 연체자 탐색
    rf_probs = rf_pipe.predict_proba(dataset.X_test)[:, 1]
    for idx in range(len(dataset.X_test)):
        if int(dataset.y_clf_test.iloc[idx]) == 1 and 0.20 <= rf_probs[idx] < 0.48:
            return idx
    return 0


def _policy_decision(prob: float) -> str:
    """3구간 비용 기반 대출 심사 정책 판정 문자열을 반환한다."""
    if prob < 0.16:
        return "자동 승인 (p < 0.16)"
    if prob < 0.50:
        return "심사 보류 / 추가 증빙 확인 (0.16 <= p < 0.50)"
    return "자동 거절 (p >= 0.50)"


def run_demo(index: int = None, case: str = "overdue") -> None:
    """단일 테스트 고객에 대한 전 모델 내부 파라미터·기여도·투표·정답·What-If를 출력한다."""
    df = load_finance_data(DEFAULT_DATA_PATH)
    dataset = split_dataset(df, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    baseline, ridge_pipe, lasso_pipe, lr_default_pipe, lr_balanced_pipe, rf_pipe = (
        _train_demo_models(dataset)
    )

    cust_idx = _pick_customer_index(dataset, baseline, lr_default_pipe, rf_pipe, case, index)
    row_df = dataset.X_test.iloc[[cust_idx]]
    row_series = dataset.X_test.iloc[cust_idx]
    true_score = float(dataset.y_reg_test.iloc[cust_idx])
    true_overdue = int(dataset.y_clf_test.iloc[cust_idx])

    # 전처리 벡터 추출
    prep = ridge_pipe.named_steps["preprocessor"]
    x_transformed = prep.transform(row_df)[0]
    feat_names = get_transformed_feature_names(prep)
    age_group_val = prep.named_steps["age_group_adder"].transform(row_df)["age_group"].iloc[0]

    # 1. 규칙 기반 베이스라인
    risk_pts, triggered_rules = baseline.score_single_customer(row_series)
    base_pred = int(baseline.predict(row_df)[0])
    base_prob = float(baseline.predict_proba(row_df)[0])

    # 2. 회귀 (Ridge & Lasso)
    ridge_model = ridge_pipe.named_steps["model"]
    lasso_model = lasso_pipe.named_steps["model"]
    ridge_pred = float(np.clip(ridge_pipe.predict(row_df)[0], 0.0, 1000.0))
    lasso_pred = float(np.clip(lasso_pipe.predict(row_df)[0], 0.0, 1000.0))

    # 3. 로지스틱 회귀 (Default vs Balanced)
    lr_def_prob = float(lr_default_pipe.predict_proba(row_df)[0, 1])
    lr_def_pred = int(lr_default_pipe.predict(row_df)[0])
    lr_bal_prob = float(lr_balanced_pipe.predict_proba(row_df)[0, 1])
    lr_bal_pred = int(lr_balanced_pipe.predict(row_df)[0])
    n_train = len(dataset.y_clf_train)
    n_neg = int((dataset.y_clf_train == 0).sum())
    n_pos = int((dataset.y_clf_train == 1).sum())
    w_neg = n_train / (2.0 * n_neg)
    w_pos = n_train / (2.0 * n_pos)

    # 4. RandomForest 100그루 개별 투표 분석
    rf_model = rf_pipe.named_steps["model"]
    x_rf = rf_pipe.named_steps["preprocessor"].transform(row_df)
    tree_probs = np.array([tree.predict_proba(x_rf)[0, 1] for tree in rf_model.estimators_])
    tree_votes_overdue = int(np.sum(tree_probs >= 0.5))
    tree_votes_normal = int(len(rf_model.estimators_) - tree_votes_overdue)
    tree_depths = [tree.get_depth() for tree in rf_model.estimators_]
    rf_prob = float(rf_pipe.predict_proba(row_df)[0, 1])
    rf_pred_default = int(rf_prob >= 0.50)
    rf_pred_cost = int(rf_prob >= 0.16)

    # 5. What-If 가상 개선 시뮬레이션 (최근 연체 0회, 부채비율 0.30으로 개선 가정)
    what_if_df = row_df.copy()
    what_if_df.loc[:, "overdue_count_6m"] = 0
    what_if_df.loc[:, "debt_ratio"] = 0.30
    what_if_score = float(np.clip(ridge_pipe.predict(what_if_df)[0], 0.0, 1000.0))
    what_if_prob = float(rf_pipe.predict_proba(what_if_df)[0, 1])

    print("=" * 84)
    print(f"  [라이브 시연: 테스트 고객 #{cust_idx}번 X-Ray 신용·연체 심사 리포트]")
    print("=" * 84)
    print("\n[1] 고객 원시 입력 정보 (6개 피처) & 전처리 결과")
    print("-" * 84)
    print(
        f"  나이: {int(row_series['age'])}세 (파생 age_group='{age_group_val}') | "
        f"연 소득: {int(row_series['annual_income']):,}만 원 | 소비점수: {int(row_series['spending_score'])}점"
    )
    print(
        f"  부채비율: {row_series['debt_ratio']:.2f} | "
        f"보유 카드: {int(row_series['credit_card_count'])}장 | "
        f"최근 6개월 연체: {int(row_series['overdue_count_6m'])}회"
    )

    print("\n[2] 인간 규칙 기반 베이스라인 (6개 if-else 체크리스트)")
    print("-" * 84)
    print(f"  발동된 규칙 : {triggered_rules if triggered_rules else ['없음 (0점)']}")
    print(
        f"  누적 위험점수: {risk_pts} / 12점 (커트라인 >= 2점) -> "
        f"예측: {'연체(1)' if base_pred == 1 else '정상(0)'} (위험도 근사 {base_prob*100:.1f}%)"
    )

    print("\n[3] 신용 점수 예측 (회귀 모델: Ridge & Lasso, alpha=1.0 규제 적용)")
    print("-" * 84)
    print(
        f"  Ridge(alpha=1.0) 절편(편향 b): {ridge_model.intercept_:.2f}점 | "
        f"예측 신용점수: {ridge_pred:.1f}점 (Lasso 예측: {lasso_pred:.1f}점)"
    )
    print(f"  {'피처명':<20} | {'표준화값(z)':>10} | {'Ridge 가중치(w)':>14} | {'점수 기여도(w*z)':>15}")
    print("  " + "-" * 68)
    for name, z_val, w_val in zip(feat_names[:6], x_transformed[:6], ridge_model.coef_[:6]):
        print(f"  {name:<20} | {z_val:>+10.3f} | {w_val:>+14.2f} | {w_val * z_val:>+14.2f}점")

    print("\n[4] 연체 위험 분류 (1): 로지스틱 회귀 Default vs Balanced 비교")
    print("-" * 84)
    print(
        f"  Balanced 클래스 가중치: 정상(0) x{w_neg:.2f} vs 연체(1) x{w_pos:.2f} "
        f"(연체 오답 벌점 {w_pos / w_neg:.2f}배)"
    )
    print(
        f"  - LogisticRegression (Default)  : 연체 확률 {lr_def_prob*100:5.1f}% -> "
        f"판정: {'연체(1)' if lr_def_pred == 1 else '정상(0)'}"
    )
    print(
        f"  - LogisticRegression (Balanced) : 연체 확률 {lr_bal_prob*100:5.1f}% -> "
        f"판정: {'연체(1)' if lr_bal_pred == 1 else '정상(0)'}"
    )

    print("\n[5] 연체 위험 분류 (2): 최적 RandomForest 앙상블 100그루 투표 해부")
    print("-" * 84)
    print(
        f"  최적 설계도: n_estimators={rf_model.n_estimators}, max_depth={rf_model.max_depth}, "
        f"min_samples_split={rf_model.min_samples_split}, min_samples_leaf={rf_model.min_samples_leaf}, "
        f"class_weight='{rf_model.class_weight}'"
    )
    print(
        f"  실제 학습된 나무 깊이: 평균 {np.mean(tree_depths):.1f}층 "
        f"(최소 {min(tree_depths)}층 ~ 최대 {max(tree_depths)}층)"
    )
    print(
        f"  100그루 개별 투표 결과: 연체 투표 {tree_votes_overdue}그루 vs 정상 투표 {tree_votes_normal}그루"
    )
    print(f"  100그루 평균 연체 확률: {rf_prob*100:.2f}% (p = {rf_prob:.4f})")

    print("\n[6] 비즈니스 비용 기반 최종 대출 심사 판정 (FN=500만 원 vs FP=50만 원)")
    print("-" * 84)
    exp_approve_loss = rf_prob * 500.0
    exp_reject_loss = (1.0 - rf_prob) * 50.0
    print(
        f"  기대 손실 비교: 승인 시 부도 기대손실 {exp_approve_loss:.1f}만 원 vs "
        f"거절 시 기회손실 {exp_reject_loss:.1f}만 원"
    )
    print(f"  - 기본 임계값(0.50) 판정 : {'연체 거절(1)' if rf_pred_default == 1 else '정상 승인(0)'}")
    print(f"  - 비용 최적 3구간 정책   : {_policy_decision(rf_prob)}")

    print("\n[7] 실제 정답 공개 (Ground Truth) & 모델별 적중 채점표")
    print("-" * 84)
    print(
        f"  ★ 실제 신용점수: {true_score:.0f}점 (Ridge 예측 {ridge_pred:.1f}점, 오차 {ridge_pred - true_score:+.1f}점)"
    )
    print(f"  ★ 실제 연체여부: {'연체(1)' if true_overdue == 1 else '정상(0)'}")
    print(
        f"  - 인간 규칙 베이스라인 : {'적중 [O]' if base_pred == true_overdue else '실패 [X]'} | "
        f"LR(Default): {'적중 [O]' if lr_def_pred == true_overdue else '실패 [X]'} | "
        f"LR(Balanced): {'적중 [O]' if lr_bal_pred == true_overdue else '실패 [X]'} | "
        f"RF(기본0.50): {'적중 [O]' if rf_pred_default == true_overdue else '실패 [X]'} | "
        f"RF(비용0.16): {'적중 [O]' if rf_pred_cost == true_overdue else '실패 [X]'}"
    )

    print("\n[8] [시연 보너스] What-If 가상 개선 시뮬레이션")
    print("-" * 84)
    print("  가정: 이 고객이 '최근 6개월 연체 -> 0회', '부채비율 -> 0.30'으로 재무 상태를 개선한다면?")
    print(
        f"  -> 신용점수: {ridge_pred:.1f}점 -> {what_if_score:.1f}점 ({what_if_score - ridge_pred:+.1f}점 상승)"
    )
    print(
        f"  -> 연체확률: {rf_prob*100:.1f}% -> {what_if_prob*100:.1f}% "
        f"| 심사결과: {_policy_decision(what_if_prob)}"
    )
    print("=" * 84)


def main() -> None:
    """CLI 엔트리포인트."""
    _configure_utf8()
    parser = argparse.ArgumentParser(description="단일 테스트 고객 X-Ray 시연 스크립트")
    parser.add_argument("--index", type=int, default=None, help="Test Set 고객 인덱스 (0~1999)")
    parser.add_argument(
        "--case",
        choices=["overdue", "normal", "boundary"],
        default="overdue",
        help="자동 추천 시연 케이스 (overdue: 실제 연체자, normal: 정상 고객, boundary: 보류 구간 연체자)",
    )
    args = parser.parse_args()
    run_demo(index=args.index, case=args.case)


if __name__ == "__main__":
    main()
