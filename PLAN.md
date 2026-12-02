# 📋 프로젝트 구현 계획서 (PLAN.md)

## 1. 프로젝트 개요
- **프로젝트명**: 금융 신용 점수 예측(회귀) 및 연체 위험 예측(분류) ML 파이프라인 (`codyssey-a5-01`)
- **핵심 목표**: 시중은행 신용리스크 심사 시나리오에서 규칙 기반 베이스라인 모델과 머신러닝 지도학습 모델(회귀/분류/앙상블)을 정량적으로 비교하고, 데이터 누수(Data Leakage) 없는 재현 가능한 ML 파이프라인을 구축한다.
- **개발 환경 및 제약 조건**:
  - Python 3.10+ (현재 환경: Python 3.11.5)
  - 필수 라이브러리만 사용: `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn` (딥러닝 프레임워크 PyTorch/TensorFlow 금지, 외부 데이터 금지)
  - 불균형 처리: 환경 호환성과 최소 의존성을 위해 `scikit-learn` 내장 `class_weight='balanced'` 적용
  - 앙상블 최적화: `RandomForestClassifier` + `GridSearchCV` (파라미터당 후보 5개 이하, 총 조합 100개 이하)
  - 재현성: `RANDOM_STATE = 42`, Train/Test 8:2 Stratified Split, 5-Fold Cross-Validation
  - 형상 관리: `.gitignore`로 `*.csv` 제외, 기능 단위(전처리, 모델링, 테스트, 문서화 등) 커밋 로그 기록

---

## 2. 요구사항 분해 및 모듈 설계 (SRP: 단일 책임 원칙)

```text
codyssey-a5-01/
├── data_gen.py                          # [데이터 생성] 10,000건 가상 금융 데이터 생성 (원본 코드 100% 유지)
├── main.py                              # [엔트리포인트] 전체 파이프라인 실행, 지표 출력, 차트/JSON 저장 CLI
├── requirements.txt                     # [환경 명세] 필수 라이브러리 및 버전 명세
├── .gitignore                           # [형상 관리] *.csv 등 데이터 및 캐시 파일 제외
├── src/
│   ├── __init__.py                      # 패키지 초기화
│   ├── config.py                        # 전역 상수, 경로, 하이퍼파라미터 후보, 한글 폰트 설정
│   ├── data_pipeline.py                 # 데이터 로드, 파생 범주형 변환기, ColumnTransformer 전처리, 8:2 분할
│   ├── baseline.py                      # 5개 이상 if-else 규칙 기반 연체 예측 베이스라인 모델
│   ├── regression_models.py             # 신용 점수 회귀 (Linear, Ridge, Lasso, Alpha별 계수 변화, 5-Fold CV)
│   ├── classification_models.py         # 연체 위험 분류 (LogisticRegression, RandomForest + GridSearchCV, 불균형 처리)
│   └── visualization.py                 # Alpha 계수 그래프, Confusion Matrix, ROC-AUC, Feature Importance 저장
├── tests/
│   └── test_pipeline.py                 # 초고속 단위 테스트 (규칙, 누수 방지, 회귀/분류/엣지케이스 검증)
├── scripts/
│   ├── generate_diagrams_matplotlib.py  # 고해상도 아키텍처 및 개념 원리 다이어그램 생성 (diagrams/*.png)
│   ├── verify_requirements.py           # 평가자 원클릭 시각적/JSON 요구사항 검증 러너
│   └── build_notebooklm_source.py       # 순수 소스 코드 단일 텍스트화 빌더
├── outputs/                             # 모델 실행 결과 차트 PNG 및 metrics_summary.json
├── diagrams/                            # 아키텍처 및 학습 원리 다이어그램 PNG
├── study/
│   ├── 핵심_코드_스터디.md               # Phase 8: 핵심 코드 7선 단어분해·비유 2단 주석 학습서
│   └── 3개월차_주니어_완전정복_가이드.md  # Phase 9: 전문용어 선정의·차트 선해독·Q&A 완전해설서
├── PLAN.md                              # Phase 1: 설계 및 마일스톤 계획서
├── 스터디.md                             # Phase 4: 원본 전문 수록, 1:1 요구사항 대조표, 주니어 비유, 다이어그램 해설
├── REPORT.md                            # Phase 5: 엔지니어링 의사결정, 엣지케이스 보완, 벤치마크 리포트
├── NOTEBOOKLM_FULL_SOURCE.txt           # Phase 6: NotebookLM용 순수 소스 코드(2단 주석 포함) 통합본
├── NOTEBOOKLM_GUIDE.md                  # Phase 6: NotebookLM 업로드 목록 및 팟캐스트 가이드
└── README.md                            # 프로젝트 개요, 실행법, 성능 비교 리포트, 평가자 검증 섹션
```

---

## 3. 모듈별 상세 설계 및 예외 처리 규격

### 3.1 `src/config.py`
- `RANDOM_STATE = 42`, `TEST_SIZE = 0.2`, `CV_FOLDS = 5`
- `RAW_FEATURE_COLS = ['age', 'annual_income', 'spending_score', 'debt_ratio', 'credit_card_count', 'overdue_count_6m']`
- `NUMERIC_FEATURES`, `CATEGORICAL_FEATURES = ['age_group']`
- `TARGET_REG = 'credit_score'`, `TARGET_CLF = 'is_overdue'`
- `ALPHA_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]`
- `RF_PARAM_GRID`: 총 36개 조합 (`n_estimators`: `[100, 200]`, `max_depth`: `[6, 12, None]`, `min_samples_split`: `[2, 5, 10]`, `min_samples_leaf`: `[1, 3]`) — 가이드 기준(파라미터당 5개 이하, 총 100개 이하) 준수
- Windows/macOS/Linux 환경별 한글 폰트 자동 탐색(`Malgun Gothic` → `NanumGothic` → `AppleGothic` → `DejaVu Sans`)

### 3.2 `src/data_pipeline.py`
- **데이터 누수(Data Leakage) 원천 차단**:
  - `load_finance_data(csv_path)`: 파일 존재 여부, 필수 컬럼 누락, 빈 데이터프레임 예외 검증 (`FileNotFoundError`, `ValueError`).
  - `split_data(df)`: `train_test_split(..., test_size=0.2, random_state=42, stratify=df['is_overdue'])`로 회귀/분류 공통 인덱스를 동일하게 분할.
  - `AgeGroupFeatureAdder(BaseEstimator, TransformerMixin)`: 원본 `finance_data.csv`를 수정하지 않고 파이프라인 내부에서 `age`를 연령대 범주(`20s`, `30s`, `40s`, `50s`, `60s+`)로 파생.
  - `build_preprocessor()`: `ColumnTransformer` 구성
    - 수치형 파이프라인: `SimpleImputer(strategy='median')` → `StandardScaler()`
    - 범주형 파이프라인: `SimpleImputer(strategy='most_frequent')` → `OneHotEncoder(handle_unknown='ignore', sparse_output=False)`
  - 모든 `fit`은 `Pipeline` 내부에서 Train Set에만 실행됨.

### 3.3 `src/baseline.py`
- `RuleBasedCreditBaseline`:
  - 입력: 6개 원시 피처만 사용 (`credit_score` 미사용으로 데이터 누수 차단).
  - 최소 5개 이상의 명시적 `if-else` 규칙 구현:
    1. 최근 6개월 연체 횟수 `overdue_count_6m >= 3` → 고위험(+3점)
    2. 연 소득 `annual_income < 3000` (만원) AND 부채 비율 `debt_ratio >= 0.7` → 고위험(+3점)
    3. 부채 비율 `debt_ratio >= 0.8` AND 연체 횟수 `overdue_count_6m >= 1` → 고위험(+2점)
    4. 연 소득 `annual_income < 2500` AND 연체 횟수 `overdue_count_6m >= 1` → 중위험(+2점)
    5. 부채 비율 `debt_ratio >= 0.65` AND 소비 점수 `spending_score >= 70` → 주의(+1점)
    6. 보유 신용카드 `credit_card_count >= 7` AND 부채 비율 `debt_ratio >= 0.6` → 주의(+1점)
  - 위험 점수 합계 `>= 2`이면 연체(1), 미만이면 정상(0) 예측, 정규화 점수(`[0, 1]`)를 확률 근사값으로 반환하여 AUC 계산 지원.
  - 측정 지표: `Accuracy`, `Precision`, `Recall`, `F1-Score`, `ROC-AUC`.

### 3.4 `src/regression_models.py`
- 모델: `LinearRegression`, `Ridge`, `Lasso` (모두 `Pipeline([age_group, preprocessor, model])`)
- Alpha 변화 실험: `alpha ∈ [0.01, 0.1, 1, 10, 100]`에 대해 Ridge 및 Lasso 각각의 계수 변화 추적.
- 예측값 후처리: `np.clip(y_pred, 0.0, 1000.0)`으로 신용 점수 범위(0~1000) 보장.
- 평가 지표: `RMSE`, `MAE`, `R²` (Test Set 및 5-Fold CV 평균 산출).

### 3.5 `src/classification_models.py`
- 모델 구성:
  1. `LogisticRegression (Default)` — 불균형 미처리 대조군
  2. `LogisticRegression (Balanced)` — `class_weight='balanced'` 적용
  3. `RandomForest (GridSearchCV + Balanced)` — 앙상블 + `class_weight='balanced'` + 5-Fold Stratified `GridSearchCV(scoring='f1')`
- 평가 지표: `Accuracy`, `Precision`, `Recall`, `F1-Score`, `ROC-AUC`, `Confusion Matrix`.
- Feature Importance 추출: 최적 Random Forest 모델의 `feature_importances_`와 변환된 피처명을 매핑하여 내림차순 정렬.

### 3.6 `src/visualization.py`
- 저장 차트 (DPI 150, 상대경로 `outputs/*.png`):
  1. `outputs/regression_alpha_coefficients.png`: Ridge & Lasso Alpha별 회귀 계수 변화 그래프 (2패널)
  2. `outputs/classification_confusion_matrix.png`: 베이스라인 vs ML 모델 Confusion Matrix 비교 히트맵
  3. `outputs/classification_roc_auc.png`: 베이스라인 + 분류 모델 ROC-AUC 곡선 및 AUC 값 범례 명시
  4. `outputs/feature_importance.png`: 최적 Random Forest 특징 중요도 가로 막대 그래프

---

## 4. CLI 인터페이스 (`main.py`)
- 기본 실행: `python main.py`
- 옵션:
  - `--data`: 입력 CSV 경로 (기본값: `finance_data.csv`)
  - `--output-dir`: 결과 차트 및 JSON 저장 경로 (기본값: `outputs`)
  - `--skip-plots`: 차트 저장 생략 (빠른 벤치마크/테스트용)

---

## 5. 단계별 마일스톤 및 Git 커밋 계획
1. `chore: initialize project structure, PLAN.md, and requirements`
2. `feat(data): add data generation script and leakage-free preprocessing pipeline`
3. `feat(models): implement rule-based baseline, regression, classification, and visualizations`
4. `test: add fast unit tests covering baseline, pipeline, models, and edge cases`
5. `docs(study): generate matplotlib diagrams and write 스터디.md`
6. `docs(report): add REPORT.md, evaluator runner, and complete README.md`
7. `docs(comments): add 2-tier technical and analogy comments across all source files`
8. `docs(learning): build NotebookLM source bundle, guide, and junior mastery docs`
