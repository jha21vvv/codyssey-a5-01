# 🏦 금융 신용 점수(회귀) 및 연체 위험(분류) ML 파이프라인 (`codyssey-a5-01`)

시중은행의 신용리스크 심사 시나리오를 바탕으로 **규칙 기반 베이스라인(6개 if-else 규칙)**과 **머신러닝 지도학습 파이프라인(회귀·분류·앙상블)**의 성능을 정량적으로 비교·검증하는 프로젝트입니다.

![전체 ML 파이프라인 아키텍처](diagrams/01_ml_pipeline_architecture.png)

---

## 1. 프로젝트 개요 및 핵심 특징

- **이중 예측 파이프라인 (회귀 + 분류)**: 동일한 6개 고객 변수(`age`, `annual_income`, `spending_score`, `debt_ratio`, `credit_card_count`, `overdue_count_6m`)로 **신용 점수 예측(0~1000점 회귀)**과 **연체 위험 예측(0/1 분류 및 확률)**을 동시에 수행합니다.
- **데이터 누수(Data Leakage) 0% 보장**: 8:2 계층적 분할(`Stratified`, `random_state=42`)을 선행한 뒤, `Scikit-learn Pipeline` + `ColumnTransformer` 내부에서만 Train Set 기준 대치(`SimpleImputer`)·스케일링(`StandardScaler`)·인코딩(`OneHotEncoder`)을 `fit`합니다.
- **규제(L1/L2) 및 클래스 불균형 극복**: 회귀에서는 `Ridge`/`Lasso`의 Alpha별(`0.01~100`) 계수 수축을 시각화하고, 분류에서는 12.01% 연체 불균형을 `class_weight='balanced'`와 `RandomForest` + `GridSearchCV`(36조합, 5-Fold Stratified CV)로 해결했습니다.
- **최소 의존성 준수**: 딥러닝 프레임워크 및 외부 데이터 없이 필수 라이브러리(`pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`)만으로 구현했습니다.

---

## 2. 실행 방법

### 2.1 환경 설치
```bash
pip install -r requirements.txt
```

### 2.2 가상 금융 데이터 생성 (`finance_data.csv`, 10,000건)
> `.gitignore`에 `*.csv`가 등록되어 있어 데이터 파일은 Git 저장소에 업로드되지 않습니다.
```bash
python data_gen.py
```

### 2.3 전체 ML 파이프라인 실행 및 차트 생성
```bash
python main.py
```
- 생성 산출물: `outputs/metrics_summary.json` 및 4종 시각화 PNG (`outputs/*.png`)

### 2.4 단위 테스트 실행
```bash
python -m unittest discover -s tests -v
```

---

## 3. 성능 비교 리포트

### 3.1 베이스라인 vs 머신러닝 연체 예측(분류) 성능 비교표
| 모델명 | Accuracy | Precision | Recall | F1-Score | ROC-AUC | 비고 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Rule-Based Baseline (6 Rules)** | 0.8115 | 0.3665 | 0.7833 | 0.4993 | 0.8438 | 6개 if-else 수동 규칙 |
| LogisticRegression (Default) | **0.9210** | **0.7135** | 0.5708 | 0.6343 | **0.9502** | 불균형 미처리 (연체자 43% 놓침) |
| LogisticRegression (Balanced) | 0.8790 | 0.4976 | **0.8750** | 0.6344 | 0.9499 | `class_weight='balanced'` 적용 |
| **RandomForest (GridSearchCV + Balanced)** | 0.9045 | 0.5783 | 0.7542 | **0.6546** | 0.9407 | **최고 F1-Score** (36조합 최적화) |

- **정량적 비교 요약**:
  - 머신러닝 앙상블(`RandomForest`)은 규칙 기반 베이스라인 대비 **F1-Score +0.1553 (+31.1% 상대 향상)**, **ROC-AUC +0.0969**, **Accuracy +9.30%p**를 기록했습니다.
  - `class_weight='balanced'` 적용 시 `LogisticRegression`의 연체 탐지율(Recall)이 `0.5708 → 0.8750`(+30.4%p)으로 크게 개선되어, 불균형 금융 데이터에서 가중치 보정의 효과를 정량적으로 입증했습니다.

### 3.2 신용 점수 예측(회귀) 성능 비교표 (0~1000점 범위)
| 모델명 | 5-Fold CV RMSE | Test RMSE | Test MAE | Test R² |
| :--- | :---: | :---: | :---: | :---: |
| LinearRegression | 29.583 | 30.132 | 23.931 | 0.8611 |
| **Ridge (alpha=1.0)** | **29.590** | **30.132** | **23.931** | **0.8611** |
| Lasso (alpha=1.0) | 29.609 | 30.220 | 23.977 | 0.8603 |

> 데이터 생성 시 주입된 노이즈 표준편차($\sigma=30.0$)에 근접한 Test RMSE `30.132` 및 R² `0.8611`을 달성했습니다.

---

## 4. 핵심 시각화 결과

### 4.1 규제 강도(Alpha)별 회귀 계수 변화 (Ridge vs Lasso)
![Alpha별 회귀 계수 변화](outputs/regression_alpha_coefficients.png)

### 4.2 연체 위험 분류 모델 Confusion Matrix 비교
![Confusion Matrix 비교](outputs/classification_confusion_matrix.png)

### 4.3 베이스라인 vs ML 모델 ROC-AUC 곡선
![ROC-AUC 곡선](outputs/classification_roc_auc.png)

### 4.4 Random Forest 특징 중요도 (Feature Importance)
![특징 중요도](outputs/feature_importance.png)

> **📌 특징 중요도(Feature Importance) 해석 3줄 요약**
> 1. **연 소득(`annual_income`, 48.05%)**, **최근 6개월 연체 횟수(`overdue_count_6m`, 21.12%)**, **소득 대비 부채 비율(`debt_ratio`, 16.95%)** 상위 3개 변수가 전체 예측 기여도의 **86.1%**를 차지하며 연체 위험 판정의 핵심 동인임을 입증했습니다.
> 2. 반면 **소비 점수(`spending_score`, 5.34%)**, **나이(`age`, 4.06%)**, **보유 신용카드 수(`credit_card_count`, 2.72%)** 및 파생 연령대 변수는 낮은 중요도를 보여, 실제 상환 능력과 직결되지 않는 잡음 변수임을 모델이 스스로 걸러냈습니다.
> 3. 따라서 실무 대출 심사에서는 고객의 소득 안정성과 단기 연체 이력, 부채 비율을 최우선 심사 지표로 삼고 임계값을 정책적으로 관리하는 것이 가장 효과적입니다.

---

### 4.5 앙상블의 이론적 효과(편향·분산 감소) 및 5-Fold CV 분산 감소 실증

- **이론적 근거 (배깅 vs 부스팅)**:
  - 단일 결정나무(`DecisionTree`)는 데이터를 깊게 분할해 **편향(Bias)은 매우 낮지만**, 훈련 데이터 변화에 민감한 **높은 분산(High Variance, 과대적합)**을 가집니다.
  - **Random Forest(배깅 + 피처 서브샘플링)**는 부트스트랩 표본과 분할 시 무작위 피처 선택으로 트리 간 상관계수 $\rho$를 낮춘 $B$개의 트리를 평균내어 분산을 $\text{Var}(\bar{T}) = \rho \sigma^2 + \frac{1-\rho}{B}\sigma^2$로 크게 줄입니다. (반면 부스팅 계열인 XGBoost는 잔차를 순차 보정해 주로 **편향 감소**에 강점을 가집니다.)
- **5-Fold Stratified CV 실증 비교 (단일 결정나무 vs Random Forest 앙상블)**:

| 모델 | Train F1 평균 | 5-Fold CV F1 (평균 ± 표준편차) | 5-Fold CV AUC (평균 ± 표준편차) | Train–Val 격차(과적합) |
| :--- | :---: | :---: | :---: | :---: |
| 단일 결정나무 (`DecisionTree`) | 1.0000 | 0.5458 ± 0.0306 | 0.7411 ± 0.0192 | 0.4542 |
| **앙상블 (`RandomForest`, 100그루)** | **0.8308** | **0.6716 ± 0.0236** | **0.9463 ± 0.0073** | **0.1592** |
| **앙상블 개선 효과** | 과적합 완화 | **CV F1 Std -22.9% 감소**, 평균 +0.1258 | **CV AUC Std -62.0% 감소**, 평균 +0.2052 | **격차 -0.2950 감소** |

---

### 4.6 오탐(FP)·미탐(FN) 비즈니스 위해도 비교 및 비용 기반 임계값 조정

#### 1) 금융 대출 심사 비즈니스 비용 행렬 (위해도 비교)
| 오류 유형 | 정의 | 은행 비즈니스 위해도 | 건당 가정 손실 비용 |
| :--- | :--- | :--- | :---: |
| **미탐 (FN)** | 실제 연체 고객(1)을 정상(0)으로 오분류 → 대출 승인 | **대출 원금 부도 손실 (최대 위험)** | **500만 원** ($C_{\text{FN}}$) |
| **오탐 (FP)** | 실제 정상 고객(0)을 연체(1)로 오분류 → 대출 거절 | 이자 수익 및 고객 이탈 기회 손실 | **50만 원** ($C_{\text{FP}}$) |

> **핵심 판단**: 은행 심사에서는 미탐(FN)의 금전적 위해도가 오탐(FP)의 **10배**($C_{\text{FN}} : C_{\text{FP}} = 10 : 1$)에 달하므로, 기본 임계값 `0.50`을 그대로 쓰면 연체자 미탐(FN)으로 인한 손실이 과도하게 커집니다.

#### 2) 비용 기반 임계값 조정 절차 (Step-by-Step)
1. **비용 행렬 정의**: 도메인 리스크 팀과 협의해 $C_{\text{FN}}=500$만 원, $C_{\text{FP}}=50$만 원 설정.
2. **이론적 기준점 산출**: 베이즈 결정 이론 기준 $t^* = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}} = \frac{50}{550} \approx 0.0909$ (단, `class_weight='balanced'`로 확률이 보정된 모델은 실증 탐색 필수).
3. **실증 임계값 스윕**: `src/classification_models.py`의 `optimize_cost_based_threshold()`로 $t \in [0.05, 0.95]$를 0.01 단위로 탐색해 $\text{Total Cost}(t) = \text{FN}(t) \cdot C_{\text{FN}} + \text{FP}(t) \cdot C_{\text{FP}}$ 최솟값 탐색.
4. **3구간 심사 정책 배포**: `p < 0.16` 자동 승인 / `0.16 ≤ p < 0.50` **심사 보류(추가 소득·재직 증빙 확인으로 오탐 구제)** / `p ≥ 0.50` 자동 거절.

#### 3) 임계값 조정 실증 결과 (Test Set 2,000건, RandomForest)
| 구분 | 임계값 ($t$) | 미탐 (FN) | 오탐 (FP) | Recall | Precision | 총 예상 손실 비용 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 기본 임계값 | 0.50 | 59건 | 132건 | 0.7542 | 0.5783 | 36,100만 원 |
| **비용 최적 임계값** | **0.16** | **12건 (-47건)** | 374건 | **0.9500** | 0.3787 | **24,700만 원 (-31.58%, 1억 1,400만 원 절감)** |

![비용 기반 임계값 최적화 곡선](outputs/threshold_cost_curve.png)

---

### 4.7 운영 제약(대기시간·리소스) 기반 서비스 우선순위(정확도 vs 속도) 모델 선택 기준표

실제 은행 서비스 운영에서는 **정확도(F1/Recall)와 추론 속도·메모리 리소스 간의 트레이드오프**를 명시적 기준으로 관리해야 합니다. `src/classification_models.py`의 `benchmark_and_select_model()`과 CLI 옵션(`python main.py --service-priority [speed|accuracy|balanced]`)으로 운영 제약별 권장 모델을 자동 결정합니다.

#### 1) 모델별 실측 추론 속도 및 리소스 벤치마크 (Test Set 2,000건 기준)
| 모델명 | F1-Score | Recall | ROC-AUC | 2,000건 배치 추론 | 단건 대기시간 | 직렬화 모델 크기 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Rule-Based Baseline (6 Rules) | 0.4993 | 0.7833 | 0.8438 | 89.62 ms | 0.0448 ms/req | **0.1 KB** |
| LogisticRegression (Default) | 0.6343 | 0.5708 | **0.9502** | **6.45 ms** | **0.0032 ms/req** | **3.3 KB** |
| **LogisticRegression (Balanced)** | 0.6344 | **0.8750** | 0.9499 | **7.78 ms** | **0.0039 ms/req** | **3.3 KB** |
| **RandomForest (GridSearchCV + Balanced)** | **0.6546** | 0.7542 | 0.9407 | 34.34 ms | 0.0172 ms/req | 4,772.1 KB (~4.66 MB) |

#### 2) 운영 제약(대기시간·리소스) 기반 모델 선택 기준표
| 서비스 시나리오 | 우선순위 | 대기시간 SLA | 메모리/리소스 제약 | 권장 모델 | 명시적 선택 근거 |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **초저지연 실시간 사전 한도 조회 / 모바일·에지 API** | **속도·리소스 최우선 (`speed`)** | `< 1 ms/req` (초고트래픽) | `< 1 MB` 초경량 컨테이너 | **`LogisticRegression (Balanced)`** | RF 대비 **4.4배 빠른 추론(0.0039 ms/req)** 및 **1,446배 작은 모델 크기(3.3 KB)**를 유지하면서 Recall `0.8750`, AUC `0.9499` 확보 |
| **정밀 대출 본심사 / 일괄 배치 리스크 평가** | **정확도·F1 최우선 (`accuracy`)** | `<= 50 ms/req` 또는 비동기 배치 | `>= 10 MB` 일반 서버 | **`RandomForest (GridSearchCV + Balanced)`** | 전체 모델 중 **최고 F1-Score(`0.6546`)** 달성, 비선형 상호작용 포착 및 비용 기반 임계값(`t=0.16`) 적용 시 손실 `31.58%` 절감 |
| **표준 실시간 대출 심사 API (본 프로젝트 기본값)** | **SLA 균형 (`balanced`)** | `<= 10 ms/req` | 일반 API 서버 | **`RandomForest (GridSearchCV + Balanced)`** | 단건 `0.0172 ms/req`로 10 ms SLA를 여유 있게 충족하면서 최고 F1(`0.6546`) 제공 (`--service-priority balanced`) |
| **ML 서빙 장애 시 Fallback / 규제 사유서 발급** | **안정성·설명력 최우선** | 무관 | 무의존(`0.1 KB`) | **`Rule-Based Baseline (6 Rules)`** | ML 파이프라인 장애 시 즉시 대체 가능한 Circuit Breaker Fallback 및 고객 거절 사유 코드(`R1~R6`) 100% 결정론적 제공 |

---

## 5. 프로젝트 문서 가이드

- [PLAN.md](PLAN.md): 모듈 설계, 예외 규격, 마일스톤 계획서
- [스터디.md](스터디.md): 원본 과제 전문 100%, 1:1 요구사항 대조표, 아키텍처 다이어그램 3개월 차 해설
- [REPORT.md](REPORT.md): 엔지니어링 의사결정, 테스트 벤치마크, 실전 트러블슈팅 리포트
- [NOTEBOOKLM_GUIDE.md](NOTEBOOKLM_GUIDE.md): Google NotebookLM 업로드 소스 목록 및 팟캐스트 가이드
- [study/핵심_코드_스터디.md](study/핵심_코드_스터디.md): 핵심 코드 7선 단어분해·비유 2단 주석 학습서
- [study/3개월차_주니어_완전정복_가이드.md](study/3개월차_주니어_완전정복_가이드.md): 전문용어 선정의·차트 선해독·초보자 Q&A 완전해설서

---

## 6. 평가자용 원클릭 요구사항 검증 러너 (`scripts/verify_requirements.py`)

평가자는 아래 명령어 한 줄로 본 프로젝트의 **9개 핵심 요구사항(데이터 생성, `.gitignore`, 누수 방지, 베이스라인 6규칙, 회귀/분류 성능, 차트 4종, 단위 테스트 100%, 마크다운 상대경로)**이 정상 동작하는지 즉시 검증할 수 있습니다.

### 6.1 터미널 시각적 검증 실행
```bash
python scripts/verify_requirements.py
```
```text
====================================================================================
  [평가자용 원클릭 요구사항 자동 검증 리포트 (verify_requirements.py)]
====================================================================================
 [PASS] 1. 데이터 생성 (10,000건 & 불균형)              | 샘플 10,000건, 연체율 12.01%
 [PASS] 2. Git .gitignore (*.csv 제외)             | .gitignore 내 '*.csv' 패턴 등록 확인
 [PASS] 3. 8:2 분할 & 데이터 누수 방지 Pipeline        | Train 8,000 / Test 2,000, Test 극단치 주입 후에도 scaler_mean=5036.6 오염 없음
 [PASS] 4. 규칙 기반 베이스라인 (6개 if-else)           | 트리거 규칙 6개, F1=0.4993, AUC=0.8438
 [PASS] 5. 회귀 모델 (Ridge/Lasso & RMSE/MAE/R²)    | Ridge Test RMSE=30.132, R²=0.8611
 [PASS] 6. 분류 불균형 처리 & 앙상블 GridSearchCV       | GridSearch 36조합(<=100), RF F1=0.6546 vs Baseline 0.4993, AUC=0.9407
 [PASS] 7. 필수 시각화 차트 4종 생성                     | 4종 PNG 존재 확인 (누락 0건)
 [PASS] 8. 단위 테스트 스위트 (unittest)               | 전체 단위 테스트 100% PASS
 [PASS] Markdown 상대경로 이미지 규칙                   | 검사 문서 3건, 절대경로 위반 0건
------------------------------------------------------------------------------------
 총 9개 항목 중 9개 통과 (100.0%) | 소요 시간: 4.5s
====================================================================================
```

### 6.2 JSON 포맷 자동화 검증 실행
```bash
python scripts/verify_requirements.py --json
```
```json
{
  "total_checks": 9,
  "passed_checks": 9,
  "pass_rate_pct": 100.0,
  "all_passed": true
}
```
