"""최소 5개 이상의 명시적 if-else 규칙으로 구성된 신용 연체 예측 베이스라인 모듈."""

# [1차]: 반환 타입과 리스트/튜플 타입 힌트를 위해 typing 모듈에서 자료형을 불러옵니다.
# [2차]: 함수가 어떤 모양의 결과 상자를 돌려줄지 미리 적어 두기 위한 표기 도구입니다.
from typing import Dict, List, Tuple

# [1차]: 점수 배열 계산과 범위 제한(clip)을 위해 numpy를 불러옵니다.
# [2차]: 여러 고객의 위험 점수를 한 번에 묶어 계산할 빠른 계산기입니다.
import numpy as np
# [1차]: 고객 데이터프레임(DataFrame)과 단일 행(Series)을 다루기 위해 pandas를 불러옵니다.
# [2차]: 엑셀 표에서 고객 한 명씩 꺼내 심사하기 위한 표 도구입니다.
import pandas as pd
# [1차]: 분류 성능 지표(정확도·정밀도·재현율·F1·ROC-AUC·혼동행렬) 함수를 불러옵니다.
# [2차]: 심사 규칙의 성적표를 채점해 주는 공식 채점기 세트입니다.
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


# [1차]: 6개의 if-else 조건문 규칙으로 연체 위험을 판정하는 베이스라인 클래스를 정의합니다.
# [2차]: 베테랑 은행원의 수기 대출 심사 체크리스트를 파이썬 클래스로 옮겨 놓은 설계도입니다.
class RuleBasedCreditBaseline:
    """시중은행 심사역의 경험적 if-else 규칙 6개를 조합한 규칙 기반 베이스라인 모델."""

    # [1차]: 연체 판정 기준 점수(decision_threshold)와 최대 누적 점수(12점)를 초기화합니다.
    # [2차]: "위험 점수가 2점 이상 쌓이면 연체 위험 고객으로 분류하자"는 커트라인을 설정합니다.
    def __init__(self, decision_threshold: int = 2) -> None:
        """연체(1)로 판정할 최소 누적 위험 점수 임계값을 설정한다."""
        # [1차]: 인스턴스 속성으로 연체 판정 임계 점수를 저장합니다.
        # [2차]: 합격과 불합격을 가르는 커트라인 점수를 기억해 둡니다.
        self.decision_threshold = decision_threshold
        # [1차]: 6개 규칙에서 획득 가능한 이론상 최대 위험 점수 합계(3+3+2+2+1+1=12)를 저장합니다.
        # [2차]: 만점(12점)을 알아야 점수를 0~100% 확률처럼 환산할 수 있어 기준 만점을 적어 둡니다.
        self.max_risk_points = 12

    # [1차]: 고객 1명(pd.Series)의 6개 피처를 6개 if-else 규칙으로 검사해 (위험점수, 발동규칙 목록)을 반환합니다.
    # [2차]: 고객 신청서 한 장을 책상 위에 올려두고 6가지 체크박스에 하나씩 도장을 찍어 벌점을 합산합니다.
    def score_single_customer(self, row: pd.Series) -> Tuple[int, List[str]]:
        """단일 고객 레코드에 대해 6개의 명시적 if-else 규칙을 평가하여 위험 점수를 산출한다."""
        # [1차]: 누적 위험 점수를 0으로 초기화합니다.
        # [2차]: 심사 시작 전 벌점 카운터를 0점으로 맞춥니다.
        risk_points = 0
        # [1차]: 해당 고객에게 걸린 규칙 이름을 기록할 빈 리스트를 생성합니다.
        # [2차]: 왜 위험 판정을 받았는지 사유를 적어 둘 메모장을 준비합니다.
        triggered_rules: List[str] = []

        # [1차]: 고객 Series에서 6개 원시 피처 값을 실수(float)로 안전하게 추출합니다.
        # [2차]: 신청서에서 연체 횟수·연봉·부채비율·소비점수·카드수·나이를 숫자로 읽어 옵니다.
        overdue_count = float(row["overdue_count_6m"])
        annual_income = float(row["annual_income"])
        debt_ratio = float(row["debt_ratio"])
        spending_score = float(row["spending_score"])
        credit_card_count = float(row["credit_card_count"])
        age = float(row["age"])

        # 규칙 1: 최근 6개월 연체 이력 평가
        # [1차]: 최근 6개월 연체가 3회 이상이면 +3점, 2회 이상이면 +2점, 미만이면 +0점을 부여합니다.
        # [2차]: 최근 반년간 돈을 3번 이상 밀렸으면 경고 3점, 2번 밀렸으면 경고 2점을 매깁니다.
        if overdue_count >= 3:
            risk_points += 3
            triggered_rules.append("R1_SEVERE_OVERDUE")
        elif overdue_count >= 2:
            risk_points += 2
            triggered_rules.append("R1_REPEAT_OVERDUE")
        else:
            risk_points += 0

        # 규칙 2: 저소득 + 고부채 복합 위험 평가
        # [1차]: 연 소득 3,200만 원 미만이고 부채 비율이 0.65 이상이면 +3점을 부여합니다.
        # [2차]: 버는 돈은 적은데 빚 비율이 65%를 넘으면 상환이 매우 빠듯하므로 경고 3점을 줍니다.
        if annual_income < 3200 and debt_ratio >= 0.65:
            risk_points += 3
            triggered_rules.append("R2_LOW_INCOME_HIGH_DEBT")
        else:
            risk_points += 0

        # 규칙 3: 극단적 부채 비율 + 연체 이력 결합 평가
        # [1차]: 부채 비율 0.80 이상이면서 최근 연체가 1회 이상이면 +2점을 부여합니다.
        # [2차]: 소득의 80% 이상이 빚인데 연체까지 한 번이라도 있었다면 위험 신호 2점을 더합니다.
        if debt_ratio >= 0.80 and overdue_count >= 1:
            risk_points += 2
            triggered_rules.append("R3_EXTREME_DEBT_WITH_OVERDUE")
        else:
            risk_points += 0

        # 규칙 4: 저소득 구간 + 단기 연체 이력 평가
        # [1차]: 연 소득 2,600만 원 미만이면서 최근 연체가 1회 이상이면 +2점을 부여합니다.
        # [2차]: 소득 여유가 적은 구간에서 최근 연체가 발생했다면 추가 경고 2점을 매깁니다.
        if annual_income < 2600 and overdue_count >= 1:
            risk_points += 2
            triggered_rules.append("R4_LOW_INCOME_WITH_OVERDUE")
        else:
            risk_points += 0

        # 규칙 5: 높은 부채 비율 대비 과소비 성향 평가
        # [1차]: 부채 비율 0.65 이상이고 소비 점수가 70점 이상이면 +1점을 부여합니다.
        # [2차]: 빚이 많은 상태에서 소비까지 활발하다면 주의 표시로 1점을 추가합니다.
        if debt_ratio >= 0.65 and spending_score >= 70:
            risk_points += 1
            triggered_rules.append("R5_HIGH_DEBT_HIGH_SPENDING")
        else:
            risk_points += 0

        # 규칙 6: 다중 신용카드 보유 + 높은 부채 또는 사회초년생 저소득 평가
        # [1차]: 카드 7장 이상+부채 0.60 이상이거나, 26세 미만+연소득 2,200만 원 미만이면 +1점을 부여합니다.
        # [2차]: 카드 돌려막기 위험이 있거나 초기 소득이 매우 낮은 사회초년생에게 주의 1점을 추가합니다.
        if (credit_card_count >= 7 and debt_ratio >= 0.60) or (
            age < 26 and annual_income < 2200
        ):
            risk_points += 1
            triggered_rules.append("R6_CARD_OVERLOAD_OR_YOUNG_LOW_INCOME")
        else:
            risk_points += 0

        # [1차]: 최종 누적 위험 점수와 발동된 규칙 목록 튜플을 반환합니다.
        # [2차]: 채점이 끝난 총 벌점과 걸린 항목 메모장을 함께 돌려줍니다.
        return risk_points, triggered_rules

    # [1차]: 전체 고객 DataFrame의 위험 점수를 최대 점수(12)로 나누어 [0, 1] 확률 근사 배열을 반환합니다.
    # [2차]: 벌점(0~12점)을 0%~100% 사이의 위험 확률처럼 환산해 ROC-AUC 비교가 가능하게 만듭니다.
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """누적 위험 점수를 [0, 1] 범위의 연체 위험 확률 근사치로 정규화하여 반환한다."""
        # [1차]: iterrows()로 각 고객의 위험 점수를 계산해 실수형 numpy 배열로 모읍니다.
        # [2차]: 명단에 있는 모든 고객의 벌점을 한 줄씩 계산해 점수표 배열로 묶습니다.
        scores = np.array(
            [self.score_single_customer(row)[0] for _, row in X.iterrows()],
            dtype=float,
        )
        # [1차]: 점수를 max_risk_points로 나눈 뒤 0.0~1.0 범위를 벗어나지 않게 clip합니다.
        # [2차]: 12점 만점으로 나누어 0~1 사이 비율로 바꾼 뒤 안전 울타리를 칩니다.
        probs = np.clip(scores / float(self.max_risk_points), 0.0, 1.0)
        # [1차]: 계산된 연체 위험 확률 근사 배열을 반환합니다.
        # [2차]: 고객별 위험 확률 목록을 돌려줍니다.
        return probs

    # [1차]: 각 고객의 위험 점수가 decision_threshold 이상이면 1, 미만이면 0 정수 배열로 예측합니다.
    # [2차]: 벌점이 커트라인(2점) 이상이면 '연체(1)', 미만이면 '정상(0)' 도장을 찍습니다.
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """위험 점수가 decision_threshold 이상이면 1(연체), 미만이면 0(정상)을 반환한다."""
        # [1차]: 모든 행의 위험 점수를 정수 배열로 산출합니다.
        # [2차]: 고객 한 명씩 벌점을 매겨 정수 목록으로 정리합니다.
        scores = np.array(
            [self.score_single_customer(row)[0] for _, row in X.iterrows()],
            dtype=int,
        )
        # [1차]: 불리언 비교 결과를 정수(0 또는 1) 배열로 형변환해 반환합니다.
        # [2차]: 참(True)은 1(연체), 거짓(False)은 0(정상)으로 바꿔 최종 판정표를 반환합니다.
        return (scores >= self.decision_threshold).astype(int)

    # [1차]: 테스트 셋 정답(y_test)과 예측 결과를 비교해 5대 지표 및 혼동 행렬 딕셔너리를 반환합니다.
    # [2차]: 베테랑 은행원 규칙표가 시험지 2,000명에서 몇 점을 맞았는지 종합 성적표를 만듭니다.
    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, object]:
        """테스트 셋에 대해 Accuracy, Precision, Recall, F1-Score, ROC-AUC 및 혼동 행렬을 계산한다."""
        # [1차]: 테스트 고객별 이진 예측값(0/1)을 생성합니다.
        # [2차]: 시험지 고객들에게 정상/연체 도장을 찍습니다.
        y_pred = self.predict(X_test)
        # [1차]: 테스트 고객별 연속형 연체 위험 확률 근사치를 생성합니다.
        # [2차]: ROC 곡선을 그리기 위해 고객별 위험 확률 점수도 함께 뽑습니다.
        y_prob = self.predict_proba(X_test)

        # [1차]: 주요 분류 지표와 혼동 행렬, 예측 배열을 딕셔너리로 구조화합니다.
        # [2차]: 정확도·정밀도·재현율·F1·AUC 점수를 한 장의 성적표 상자에 담습니다.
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
        # [1차]: 완성된 평가 지표 딕셔너리를 반환합니다.
        # [2차]: 완성된 베이스라인 성적표를 호출자에게 건네줍니다.
        return metrics
