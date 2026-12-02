"""최소 5개 이상의 명시적 if-else 규칙으로 구성된 신용 연체 예측 베이스라인 모듈."""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


class RuleBasedCreditBaseline:
    """시중은행 심사역의 경험적 if-else 규칙 6개를 조합한 규칙 기반 베이스라인 모델."""

    def __init__(self, decision_threshold: int = 2) -> None:
        """연체(1)로 판정할 최소 누적 위험 점수 임계값을 설정한다."""
        self.decision_threshold = decision_threshold
        self.max_risk_points = 12

    def score_single_customer(self, row: pd.Series) -> Tuple[int, List[str]]:
        """단일 고객 레코드에 대해 6개의 명시적 if-else 규칙을 평가하여 위험 점수를 산출한다."""
        risk_points = 0
        triggered_rules: List[str] = []

        overdue_count = float(row["overdue_count_6m"])
        annual_income = float(row["annual_income"])
        debt_ratio = float(row["debt_ratio"])
        spending_score = float(row["spending_score"])
        credit_card_count = float(row["credit_card_count"])
        age = float(row["age"])

        # 규칙 1: 최근 6개월 연체 이력 평가
        if overdue_count >= 3:
            risk_points += 3
            triggered_rules.append("R1_SEVERE_OVERDUE")
        elif overdue_count >= 2:
            risk_points += 2
            triggered_rules.append("R1_REPEAT_OVERDUE")
        else:
            risk_points += 0

        # 규칙 2: 저소득 + 고부채 복합 위험 평가
        if annual_income < 3200 and debt_ratio >= 0.65:
            risk_points += 3
            triggered_rules.append("R2_LOW_INCOME_HIGH_DEBT")
        else:
            risk_points += 0

        # 규칙 3: 극단적 부채 비율 + 연체 이력 결합 평가
        if debt_ratio >= 0.80 and overdue_count >= 1:
            risk_points += 2
            triggered_rules.append("R3_EXTREME_DEBT_WITH_OVERDUE")
        else:
            risk_points += 0

        # 규칙 4: 저소득 구간 + 단기 연체 이력 평가
        if annual_income < 2600 and overdue_count >= 1:
            risk_points += 2
            triggered_rules.append("R4_LOW_INCOME_WITH_OVERDUE")
        else:
            risk_points += 0

        # 규칙 5: 높은 부채 비율 대비 과소비 성향 평가
        if debt_ratio >= 0.65 and spending_score >= 70:
            risk_points += 1
            triggered_rules.append("R5_HIGH_DEBT_HIGH_SPENDING")
        else:
            risk_points += 0

        # 규칙 6: 다중 신용카드 보유 + 높은 부채 또는 사회초년생 저소득 평가
        if (credit_card_count >= 7 and debt_ratio >= 0.60) or (
            age < 26 and annual_income < 2200
        ):
            risk_points += 1
            triggered_rules.append("R6_CARD_OVERLOAD_OR_YOUNG_LOW_INCOME")
        else:
            risk_points += 0

        return risk_points, triggered_rules

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """누적 위험 점수를 [0, 1] 범위의 연체 위험 확률 근사치로 정규화하여 반환한다."""
        scores = np.array(
            [self.score_single_customer(row)[0] for _, row in X.iterrows()],
            dtype=float,
        )
        probs = np.clip(scores / float(self.max_risk_points), 0.0, 1.0)
        return probs

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """위험 점수가 decision_threshold 이상이면 1(연체), 미만이면 0(정상)을 반환한다."""
        scores = np.array(
            [self.score_single_customer(row)[0] for _, row in X.iterrows()],
            dtype=int,
        )
        return (scores >= self.decision_threshold).astype(int)

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, object]:
        """테스트 셋에 대해 Accuracy, Precision, Recall, F1-Score, ROC-AUC 및 혼동 행렬을 계산한다."""
        y_pred = self.predict(X_test)
        y_prob = self.predict_proba(X_test)

        metrics: Dict[str, object] = {
            "model_name": "Rule-Based Baseline (6 Rules)",
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, y_prob)),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
            "y_pred": y_pred,
            "y_prob": y_prob,
        }
        return metrics
