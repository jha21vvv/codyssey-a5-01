# 🔬 종합 엔지니어링 리포트 (`REPORT.md`)

> 본 리포트는 금융 신용 점수 예측(회귀) 및 연체 위험 예측(분류) ML 파이프라인 구축 과정에서의 **아키텍처 의사결정, 알고리즘 선정 근거, 테스트 자동화 벤치마크, 실전 트러블슈팅 및 엣지 케이스 보완 내역**을 기록한 기술 문서입니다.

---

## 1. 핵심 아키텍처 및 알고리즘 선정 근거

### 1.1 단일 책임 원칙(SRP) 기반 6모듈 분리 설계
- `src/config.py`: 모든 상수(`RANDOM_STATE=42`, `ALPHA_GRID`, `RF_PARAM_GRID`)와 Matplotlib 한글 폰트 설정을 중앙화하여 실험 재현성 100% 보장.
- `src/data_pipeline.py`: `AgeGroupFeatureAdder` + `ColumnTransformer` + `Pipeline` 구조로 수치형(`SimpleImputer(median)` + `StandardScaler`)과 범주형(`SimpleImputer(most_frequent)` + `OneHotEncoder(handle_unknown='ignore')`) 전처리를 통합.
- `src/baseline.py`: 원시 6개 피처만 사용하는 6개 `if-else` 규칙 모델로, `credit_score` 타겟 누수를 차단한 공정한 비교 기준선 구축.
- `src/regression_models.py` / `src/classification_models.py`: 회귀(신용 점수)와 분류(연체 위험)를 동일 Train/Test 인덱스(`DatasetSplit`) 위에서 독립적으로 평가.
- `src/visualization.py`: 4종 필수 차트를 상대경로 `outputs/*.png`에 일관된 DPI(150)와 한글 폰트로 저장.

### 1.2 불균형 처리 전략: `class_weight='balanced'` 선정 이유
- **환경 호환성 & 최소 의존성**: 과제 제약 사항은 필수 라이브러리(`pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`) 중심 사용을 권장하며, 실제 실행 환경(Anaconda `scikit-learn==1.3.0`)에서 `imbalanced-learn` 호출 시 내부 `_MissingValues` 심볼 불일치 `ImportError`가 발생함을 확인.
- **성능 및 누수 안전성**: `class_weight='balanced'`는 추가 합성 샘플을 생성하지 않으면서도 소수 클래스(연체 12.01%)의 오분류 손실에 약 `4.16x` vs 정상 `0.57x`(약 7.3배)의 가중치를 부여하여, `LogisticRegression`의 Recall을 `0.5708 → 0.8750`(+30.4%p)으로 대폭 끌어올렸으며, `RandomForestClassifier`에서도 최고 F1-Score(`0.6546`)를 달성.

### 1.3 앙상블 및 GridSearchCV 복잡도 분석 + 편향·분산 감소 이론 및 실증
- **탐색 공간 설계**: `n_estimators(2) × max_depth(3) × min_samples_split(3) × min_samples_leaf(2) = 36조합` (과제 가이드: 파라미터당 5개 이하, 총 100개 이하 준수).
- **시간 복잡도**: $O(G \cdot K \cdot T \cdot N \log N)$ ($G=36$ 조합, $K=5$ 폴드, $T \le 100$ 트리, $N=6,400$ 학습 샘플). 단일 프로세스(`n_jobs=1`) 환경에서도 결정적(Deterministic)으로 수렴.
- **앙상블의 이론적 효과 (Bias–Variance Tradeoff)**:
  - 예측 오차는 $\text{Expected Error} = \text{Bias}^2 + \text{Variance} + \text{Irreducible Noise}$로 분해됩니다.
  - **배깅(Bagging) 기반 Random Forest**는 깊은 결정나무(저편향·고분산) $B$개를 부트스트랩 표본과 무작위 피처 서브샘플링으로 독립화(트리 간 상관 $\rho$ 감소)한 뒤 평균하여 분산을 $\rho\sigma^2 + \frac{1-\rho}{B}\sigma^2$로 압축합니다.
  - **부스팅(Boosting, 예: XGBoost)**은 이전 트리의 잔차를 순차 학습하여 주로 **편향(Bias) 감소**에 특화됩니다.
- **5-Fold Stratified CV 분산 감소 실증 결과 (`evaluate_ensemble_variance_reduction`)**:
  - 단일 `DecisionTreeClassifier`: Train F1 `1.0000`, CV F1 `0.5458 ± 0.0306`, CV AUC `0.7411 ± 0.0192`, Train–Val 격차 `0.4542`
  - 앙상블 `RandomForestClassifier` (100 trees): Train F1 `0.8308`, CV F1 `0.6716 ± 0.0236` (**Std -22.9%**), CV AUC `0.9463 ± 0.0073` (**Std -62.0%**), Train–Val 격차 `0.1592` (**격차 -0.2950 감소**)

### 1.4 오탐(FP) vs 미탐(FN) 비즈니스 비용 행렬 및 비용 기반 임계값 최적화
- **비즈니스 위해도 비대칭성**: 시중은행 신용대출에서 실제 연체 고객을 정상 승인하는 **미탐(FN)**은 대출 원금 손실($C_{\text{FN}}=500$만 원/건)을 초래하는 반면, 정상 고객을 거절하는 **오탐(FP)**은 이자 수익 기회 손실($C_{\text{FP}}=50$만 원/건)에 그쳐 **FN이 FP보다 10배 치명적**입니다.
- **이론적·실증적 임계값 조정 절차 (`optimize_cost_based_threshold`)**:
  1. 베이즈 이론 최적 기준: $t^* = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}} = \frac{50}{550} = 0.0909$.
  2. `class_weight='balanced'`로 확률 분포가 이동된 RandomForest에 대해 $t \in [0.05, 0.95]$ 실증 스윕 수행.
  3. **실증 결과 (Test Set 2,000건)**: 기본 임계값 `t = 0.50`에서는 `FN=59, FP=132`, 총 예상 손실 `36,100만 원`이었으나, 비용 최적 임계값 **`t = 0.16`** 적용 시 `FN=12(-47건), FP=374`, `Recall=0.9500`, 총 예상 손실 **`24,700만 원`**으로 **`11,400만 원`(-31.58%) 손실 절감**을 달성했습니다.
  4. **3구간 심사 정책 예시**: `p < 0.16` 자동 승인 / `0.16 ≤ p < 0.50` 보류(추가 증빙 심사) / `p ≥ 0.50` 자동 거절.

### 1.5 서비스 우선순위(정확도 vs 속도) 및 운영 제약 기반 모델 선택 기준
- **코드 구현**: `src/classification_models.py`의 `benchmark_and_select_model()` 및 `main.py --service-priority [speed|accuracy|balanced]`.
- **실측 벤치마크 비교 (Test 2,000건)**:
  - `LogisticRegression (Balanced)`: 단건 `0.0039 ms/req`, 모델 크기 `3.3 KB` (RF 대비 **4.4배 빠름, 1,446배 경량**), Recall `0.8750`, AUC `0.9499` → **초저지연·저리소스(`speed`) 환경 권장**.
  - `RandomForest (GridSearchCV + Balanced)`: 단건 `0.0172 ms/req`, 모델 크기 `4,772.1 KB`, 최고 F1 `0.6546` → **10ms SLA 충족 일반 서버 및 정밀 본심사(`accuracy`/`balanced`) 환경 권장**.

---

## 2. 정량 성능 분석 및 인사이트

### 2.1 신용 점수 예측 (회귀) 결과
| 모델명 | 5-Fold CV RMSE | Test RMSE | Test MAE | Test R² | 예측 범위 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| LinearRegression | 29.583 | 30.132 | 23.931 | 0.8611 | 0 ~ 1000 |
| **Ridge (alpha=1.0)** | **29.590** | **30.132** | **23.931** | **0.8611** | 0 ~ 1000 |
| Lasso (alpha=1.0) | 29.609 | 30.220 | 23.977 | 0.8603 | 0 ~ 1000 |

- **핵심 해석**: 데이터 생성 수식에 주입된 가우시안 노이즈의 표준편차가 $\sigma = 30.0$이므로, 이론적 최적 오차 하한(Bayes Error Floor)이 RMSE `30.0`입니다. 본 모델의 Test RMSE `30.132`는 이론적 한계에 근접한 최적 적합(Optimal Fit)을 달성했으며, CV RMSE(`29.59`)와 Test RMSE(`30.13`) 간 격차가 작아 과대적합이 없음을 증명합니다.

### 2.2 연체 위험 예측 (분류): 베이스라인 vs 머신러닝
| 모델명 | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Rule-Based Baseline (6 Rules) | 0.8115 | 0.3665 | 0.7833 | 0.4993 | 0.8438 |
| LogisticRegression (Default) | **0.9210** | **0.7135** | 0.5708 | 0.6343 | **0.9502** |
| LogisticRegression (Balanced) | 0.8790 | 0.4976 | **0.8750** | 0.6344 | 0.9499 |
| **RandomForest (GridSearchCV + Balanced)** | 0.9045 | 0.5783 | 0.7542 | **0.6546** | 0.9407 |

- **규칙 기반 대비 ML의 정량적 우위**:
  - 최적 앙상블 모델(`RandomForest`)은 규칙 기반 베이스라인 대비 **F1-Score +0.1553 (+31.1% 상대 향상)**, **ROC-AUC +0.0969**, **Accuracy +9.30%p**를 달성했습니다.
  - `LogisticRegression (Default)`는 정확도(92.10%)는 높지만 실제 연체자의 42.9%를 놓치는(Recall 0.5708) **정확도 함정(Accuracy Paradox)**을 보였으며, `class_weight='balanced'` 적용으로 Recall이 `0.8750`까지 급상승함을 확인했습니다.

---

## 3. 테스트 자동화 결과 및 벤치마크

| 항목 | 측정 결과 | 비고 |
| :--- | :--- | :--- |
| 테스트 프레임워크 | Python 표준 `unittest` (`tests/test_pipeline.py`) | 외부 네트워크/API 의존성 0% |
| 총 단위 테스트 수 | **11개** | 데이터 로드, 분할, 누수 방지, 6개 규칙, 회귀 수축, 분류/중요도, PNG 저장 |
| 통과율 | **100% (11 / 11 OK)** | 경고(Warning) 0건 |
| 실행 소요 시간 | **약 3.3초** | 200건 합성 픽스처 + 소형 GridSearch로 초고속 검증 |

---

## 4. 발견된 실전 엣지 케이스 및 트러블슈팅 해결 내역

| # | 발견된 엣지 케이스 / 장애 | 근본 원인 | 적용된 방어 및 해결책 |
| :---: | :--- | :--- | :--- |
| **1** | Windows 한글 사용자명 경로에서 `n_jobs=-1` 실행 시 `UnicodeEncodeError` 발생 | `joblib`의 `loky` 백엔드가 임시 폴더 경로(`C:\Users\안재현\...`)를 `ascii`로 인코딩 시도 | `cross_validate`, `RandomForestClassifier`, `GridSearchCV`에 `n_jobs=1` 적용하여 한글 경로 환경에서 100% 안정적·결정적 실행 보장 |
| **2** | `imbalanced-learn` 임포트 시 `ImportError: _MissingValues` | 로컬 Anaconda의 `scikit-learn==1.3.0`과 `imblearn` 버전 불일치 | 필수 라이브러리 제약과 호환성을 동시에 만족하는 `scikit-learn` 내장 `class_weight='balanced'` 채택 |
| **3** | Matplotlib 로그 스케일 축의 음수 기호(`\u2212`) 및 `≈` 글리프 경고 | `Malgun Gothic` 폰트에 일부 수학 기호 글리프 부재 | `mathtext.fontset="dejavusans"`, 명시적 `xticklabels(["0.01", "0.1", "1", "10", "100"])` 지정, `≈` 대신 `~` 사용으로 경고 0건 달성 |
| **4** | Windows PowerShell 콘솔 한글 출력 깨짐 위험 | Windows 기본 코드페이지(CP949)와 UTF-8 충돌 | `main.py` 및 `verify_requirements.py` 시작부에 `sys.stdout.reconfigure(encoding="utf-8")` 방어 코드 삽입 |
| **5** | 원본 CSV 무수정 제약 + 범주형 인코딩 요구사항 동시 충족 | `finance_data.csv`는 6개 수치형 피처로만 구성 | 원본 CSV는 1바이트도 수정하지 않고, 파이프라인 내부에 상태 없는 `AgeGroupFeatureAdder`를 배치해 `ColumnTransformer`가 수치형+범주형을 모두 처리하도록 설계 |
| **6** | GitHub 웹 UI 마크다운 이미지 깨짐 방어 | 로컬 절대경로(`file:///...`) 사용 시 타 환경에서 엑스박스 발생 | 모든 마크다운 문서(`README.md`, `스터디.md`, `study/*.md`)에 상대경로(`outputs/*.png`, `diagrams/*.png`) 강제 및 `verify_requirements.py` 자동 검사 포함 |
