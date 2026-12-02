# 🎧 Google NotebookLM 딥다이브 팟캐스트 학습 가이드 (`NOTEBOOKLM_GUIDE.md`)

---

## 📦 [필수] NotebookLM 업로드 추천 소스 파일 체크리스트

> **Google NotebookLM에 새 노트북을 만든 뒤, 아래 5개 파일을 그대로 업로드하세요.**  
> (NotebookLM은 `.py` 확장자 직접 업로드를 지원하지 않으므로, 순수 소스 코드는 반드시 `NOTEBOOKLM_FULL_SOURCE.txt`로 업로드합니다.)

- [ ] **`NOTEBOOKLM_FULL_SOURCE.txt`** — 순수 프로덕션 소스 코드 9개 파일 통합본 (1·2차 2단 주석 포함, 테스트/가이드 제외)
- [ ] **`스터디.md`** — 원본 과제 전문 100%, 1:1 요구사항 대조표, 아키텍처 다이어그램 해설
- [ ] **`REPORT.md`** — 핵심 아키텍처 의사결정, 정량 벤치마크, 실전 트러블슈팅 리포트
- [ ] **`study/핵심_코드_스터디.md`** — 핵심 코드 7선 단어분해·비유 2단 주석 학습서
- [ ] **`study/3개월차_주니어_완전정복_가이드.md`** — 전문용어 선정의·차트 선해독·초보자 Q&A 완전해설서

*(소스 코드를 수정한 뒤에는 `python scripts/build_notebooklm_source.py`를 실행하면 `NOTEBOOKLM_FULL_SOURCE.txt`가 즉시 갱신됩니다.)*

---

## 1. 팟캐스트 호스트 설정 및 배경 스토리

- **호스트 A (시니어 ML 아키텍트)**: 금융권 신용리스크 모델링 경력 10년 차. 데이터 누수 차단, 규제(L1/L2), 불균형 처리, 앙상블 설계의 "왜(Why)"를 명쾌하게 짚어 줍니다.
- **호스트 B (3개월 차 주니어 멘토/질문자)**: 코딩 3개월 차 입장에서 "왜 정확도가 92%인데 모델이 나쁘다는 거죠?", "왜 `imblearn` 대신 `class_weight='balanced'`를 썼나요?"처럼 청취자가 궁금해할 질문을 대신 던집니다.
- **배경 스토리**: 시중은행의 신입 신용리스크 담당자가 베테랑 은행원의 6개 `if-else` 수기 체크리스트(F1 `0.4993`)를 머신러닝 파이프라인(`RandomForest` F1 `0.6546`, AUC `0.9407`)으로 업그레이드하며 겪은 설계·검증·트러블슈팅 여정.

---

## 2. 핵심 기술적 결정 3가지 & 일상 비유 모음

1. **8:2 분할 선행 + `Pipeline` 내부 `fit` (데이터 누수 0% 차단)**
   - *비유*: 수능 시험지(Test)를 금고에 먼저 잠그고, 오직 모의고사 문제집(Train)으로만 평균·표준편차 자(눈금)를 맞춘 뒤 시험지에 적용하는 원칙.
2. **불균형 처리: `class_weight='balanced'` 채택**
   - *비유*: 100명 중 12명뿐인 연체자를 놓쳤을 때 정상 고객을 틀린 것보다 **약 7.3배 더 큰 벌점**을 매겨 모델이 "전부 정상"이라고 게으름 피우지 못하게 하는 공정한 가중치 규칙. (동시에 로컬 `sklearn 1.3.0` 환경의 `imblearn` 충돌까지 해결!)
3. **단일 모델 → `RandomForest` + 36조합 `GridSearchCV` 앙상블**
   - *비유*: 심사역 한 명의 직관에 의존하지 않고 100명의 결정나무 심사위원이 다수결로 투표하게 하되, 5번의 공정한 모의고사(Stratified 5-Fold CV)로 최강 팀 구성을 자동 선발.

---

## 3. 3개월 차 주니어가 반드시 깨달아야 할 청취 포인트 3가지

1. **정확도 함정(Accuracy Paradox)**: 연체율이 12%일 때 기본 로지스틱 회귀는 정확도 92.1%를 기록했지만 실제로는 연체자의 43%를 놓쳤습니다(Recall `0.5708`). 불균형 문제에서는 Accuracy가 아니라 **F1-Score, Recall, ROC-AUC**를 봐야 합니다.
2. **같은 데이터, 다른 문제(회귀 vs 분류)**: 완전히 동일한 6개 고객 피처라도 정답이 `credit_score`(0~1000)이면 **회귀(RMSE/MAE/R²)**, `is_overdue`(0/1)이면 **분류(Confusion Matrix/ROC-AUC)**로 모델·지표·비즈니스 의사결정(금리 vs 승인/거절)이 완전히 달라집니다.
3. **실전 엔지니어링 트러블슈팅**: Windows 한글 사용자명 경로에서의 `joblib/loky` `UnicodeEncodeError`를 `n_jobs=1`로 해결하고, 원본 CSV를 건드리지 않으면서 파이프라인 내부 파생 변수(`AgeGroupFeatureAdder`)로 `ColumnTransformer` 범주형 인코딩까지 깔끔하게 구현한 설계 감각.

---

## 4. NotebookLM `Customize Audio Overview` 전용 시스템 프롬프트

### 4.1 한국어 팟캐스트용 프롬프트 (복사-붙여넣기용)
```text
당신들은 시니어 ML 아키텍트와 3개월 차 주니어 개발자의 멘토 두 명입니다.
업로드된 소스 코드(NOTEBOOKLM_FULL_SOURCE.txt)와 스터디/리포트 문서를 바탕으로, 출퇴근길에 귀로 들으면서 금융 신용 점수(회귀) 및 연체 위험(분류) ML 파이프라인의 핵심 원리를 완벽히 이해할 수 있는 15분 분량의 딥다이브 한국어 팟캐스트를 진행해 주세요.

반드시 다음 4가지를 재미있는 일상 비유와 실제 수치로 다뤄 주세요:
1. 6개 if-else 규칙 기반 베이스라인(F1 0.4993, AUC 0.8438) 대비 RandomForest 앙상블(F1 0.6546, AUC 0.9407)이 왜 압도적으로 유리한지
2. 데이터 누수(Data Leakage)가 왜 치명적이며, Pipeline + ColumnTransformer로 어떻게 0%로 차단했는지
3. 연체율 12% 불균형 데이터에서 정확도 92.1%의 함정(Recall 0.5708)을 class_weight='balanced'(Recall 0.8750)로 어떻게 극복했는지
4. Ridge(L2) vs Lasso(L1) 규제의 차이점과, 실제 개발 중 겪은 Windows 한글 경로 loky 에러 해결 스토리
```

### 4.2 English Deep-Dive Podcast Prompt (Copy-Paste Ready)
```text
Host a 15-minute engaging Deep Dive conversation between a Senior ML Architect and a friendly Junior Developer Mentor based on the uploaded production source code (NOTEBOOKLM_FULL_SOURCE.txt) and engineering reports.

Make sure to explain these 4 core concepts with concrete numbers and everyday analogies accessible to a 3-month junior developer:
1. Why the ML ensemble (RandomForest + GridSearchCV, F1=0.6546, AUC=0.9407) decisively beats the 6-rule if-else baseline (F1=0.4993, AUC=0.8438).
2. How Data Leakage happens and how splitting first (8:2 Stratified) + wrapping AgeGroupFeatureAdder and ColumnTransformer inside a Scikit-learn Pipeline eliminates leakage completely.
3. The Accuracy Paradox on 12% imbalanced default data: why Default Logistic Regression achieves 92.1% accuracy yet misses 43% of defaulters (Recall 0.5708), and how class_weight='balanced' boosts Recall to 0.8750.
4. Ridge (L2) vs. Lasso (L1) coefficient shrinkage across alphas [0.01..100], plus the real-world Windows non-ASCII path joblib/loky troubleshooting lesson.
```
