"""데이터 로드, 파생 범주 생성, 누수 방지 전처리 파이프라인 및 데이터 분할 모듈."""

# [1차]: 데이터를 구조화된 불변/가변 컨테이너로 묶기 위해 dataclass 데코레이터를 불러옵니다.
# [2차]: Train/Test 조각 6개를 한 번에 담는 깔끔한 도시락 칸막이 상자를 만들기 위한 도구입니다.
from dataclasses import dataclass
# [1차]: 파일 존재 여부와 경로 처리를 위해 pathlib.Path를 불러옵니다.
# [2차]: 파일이 실제로 있는지 확인하고 안전하게 열어 주는 주소록 도구입니다.
from pathlib import Path
# [1차]: 함수 인자와 반환값의 타입 힌트를 지정하기 위해 typing 모듈을 불러옵니다.
# [2차]: 함수 입출구에 어떤 자료가 오가는지 미리 안내판을 세워 두는 도구입니다.
from typing import List, Tuple, Union

# [1차]: 결측치(np.nan)와 무한대 구간 경계(-np.inf, np.inf) 처리를 위해 numpy를 불러옵니다.
# [2차]: 빈칸 표시(NaN)와 아주 작은/큰 경계 숫자를 다루기 위한 수학 도구입니다.
import numpy as np
# [1차]: CSV 로딩과 DataFrame/Series 조작을 위해 pandas를 불러옵니다.
# [2차]: 고객 1만 명 표를 읽고 자르고 정리하는 엑셀 마법사입니다.
import pandas as pd
# [1차]: Scikit-learn Pipeline 호환 커스텀 변환기를 만들기 위해 BaseEstimator, TransformerMixin을 불러옵니다.
# [2차]: 우리가 직접 만든 연령대 변환기를 사이킷런 컨베이어 벨트에 딱 맞게 끼워 넣기 위한 규격 어댑터입니다.
from sklearn.base import BaseEstimator, TransformerMixin
# [1차]: 수치형과 범주형 컬럼에 서로 다른 전처리 파이프라인을 병렬 적용하기 위해 ColumnTransformer를 불러옵니다.
# [2차]: 숫자 재료는 A라인, 글자 재료는 B라인으로 나누어 손질한 뒤 다시 합쳐 주는 분기 컨베이어입니다.
from sklearn.compose import ColumnTransformer
# [1차]: 결측치(NaN)를 중앙값 또는 최빈값으로 자동 대치하기 위해 SimpleImputer를 불러옵니다.
# [2차]: 빈칸이 발견되면 대표값(중앙값/최빈값)으로 자연스럽게 메꿔 주는 빈칸 수리공입니다.
from sklearn.impute import SimpleImputer
# [1차]: 데이터를 계층적(Stratified) 8:2로 분할하기 위해 train_test_split을 불러옵니다.
# [2차]: 연체 비율을 똑같이 유지하면서 문제집(Train)과 시험지(Test)를 가르는 공정한 재단사입니다.
from sklearn.model_selection import train_test_split
# [1차]: 여러 전처리·모델 단계를 하나로 묶어 데이터 누수를 차단하기 위해 Pipeline을 불러옵니다.
# [2차]: 모든 작업 단계를 하나의 밀봉된 자동화 조립 라인으로 묶는 핵심 도구입니다.
from sklearn.pipeline import Pipeline
# [1차]: 범주형 원핫 인코딩(OneHotEncoder)과 수치형 표준화(StandardScaler)를 불러옵니다.
# [2차]: 글자 꼬리표는 0/1 스위치로 바꾸고, 숫자는 평균 0·표준편차 1로 단위를 통일하는 도구입니다.
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# [1차]: 전역 상수 모듈(src.config)에서 컬럼명·분할 비율·시드 상수를 불러옵니다.
# [2차]: 프로젝트 공통 기준표에서 컬럼 이름과 마법의 번호 42를 가져옵니다.
from src.config import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    RAW_FEATURE_COLS,
    REQUIRED_COLUMNS,
    TARGET_CLF,
    TARGET_REG,
    TEST_SIZE,
)


# [1차]: 회귀와 분류가 동일한 Train/Test 분할을 공유하도록 6개 필드를 묶은 데이터클래스입니다.
# [2차]: 공부용 문제·정답과 시험용 문제·정답을 한 가방에 정리해 두는 6칸 서류 가방입니다.
@dataclass
class DatasetSplit:
    """회귀와 분류가 동일한 Train/Test 분할을 공유하기 위한 데이터 컨테이너."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_reg_train: pd.Series
    y_reg_test: pd.Series
    y_clf_train: pd.Series
    y_clf_test: pd.Series


# [1차]: Pipeline 내부에서 age 컬럼을 연령대 범주(age_group)로 파생하는 무상태(Stateless) 변환기입니다.
# [2차]: 원본 CSV는 건드리지 않고 컨베이어 벨트 위에서 나이만 보고 '20s~60s+' 꼬리표를 붙여 주는 라벨 기계입니다.
class AgeGroupFeatureAdder(BaseEstimator, TransformerMixin):
    """원본 CSV를 수정하지 않고 파이프라인 내부에서 age 기반 범주형 변수를 파생한다."""

    # [1차]: 통계량을 학습할 필요가 없는 결정적 규칙이므로 self를 그대로 반환합니다.
    # [2차]: 따로 외울 통계가 없는 고정 규칙이라 "준비 완료!" 하고 자기 자신을 돌려줍니다.
    def fit(self, X: pd.DataFrame, y=None):
        """상태를 학습하지 않는 결정적 변환기이므로 self를 그대로 반환한다."""
        return self

    # [1차]: 입력 DataFrame을 복사한 뒤 pd.cut으로 age를 5개 연령대 구간으로 나누어 age_group 컬럼을 추가합니다.
    # [2차]: 원본 표가 상하지 않게 복사본을 뜬 뒤 나이를 20대~60대+ 5개 바구니에 나누어 담습니다.
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """입력 DataFrame의 복사본에 연령대(age_group) 범주형 컬럼을 추가한다."""
        # [1차]: 원본 객체 변경(Side Effect)을 막기 위해 DataFrame의 얕은/깊은 복사본을 만듭니다.
        # [2차]: 원본 서류에 낙서하지 않도록 복사본을 한 장 뽑습니다.
        df = X.copy()
        # [1차]: age 컬럼을 숫자로 변환하되 변환 불가 값은 NaN(errors='coerce')으로 안전 처리합니다.
        # [2차]: 나이 칸에 이상한 문자가 섞여 있어도 멈추지 않고 빈칸(NaN)으로 부드럽게 넘깁니다.
        age_series = pd.to_numeric(df["age"], errors="coerce")
        # [1차]: 연령대 구간 경계(-무한~29, 30~39, 40~49, 50~59, 60~무한)를 정의합니다.
        # [2차]: 20대·30대·40대·50대·60대 이상을 가르는 나이 칸막이를 세웁니다.
        bins = [-np.inf, 29, 39, 49, 59, np.inf]
        # [1차]: 각 구간에 부여할 문자열 라벨 5개를 정의합니다.
        # [2차]: 각 칸막이 바구니에 붙일 연령대 이름표를 준비합니다.
        labels = ["20s", "30s", "40s", "50s", "60s+"]
        # [1차]: pd.cut으로 구간화한 뒤 object 타입으로 변환해 후속 SimpleImputer/OneHotEncoder 호환성을 확보합니다.
        # [2차]: 나이를 바구니에 배정한 뒤 뒤이어 올 인코더가 읽기 쉬운 일반 텍스트 형식으로 바꿉니다.
        df["age_group"] = pd.cut(age_series, bins=bins, labels=labels).astype(object)
        # [1차]: 원래 나이가 결측치(NaN)였던 행은 age_group도 명시적으로 np.nan으로 유지합니다.
        # [2차]: 나이가 비어 있던 고객은 억지로 추측하지 않고 빈칸 그대로 두어 뒤쪽 수리공(Imputer)에게 맡깁니다.
        df.loc[age_series.isna(), "age_group"] = np.nan
        # [1차]: age_group 컬럼이 추가된 새 DataFrame을 반환합니다.
        # [2차]: 연령대 꼬리표가 붙은 복사본 표를 다음 공정으로 넘깁니다.
        return df


# [1차]: CSV 파일 경로를 검증하고 필수 8개 컬럼 존재 여부 및 비어 있지 않음을 확인한 뒤 DataFrame을 반환합니다.
# [2차]: 고객 명단 파일이 진짜 있는지, 텅 비진 않았는지, 빠진 항목은 없는지 입구에서 꼼꼼히 검문합니다.
def load_finance_data(csv_path: Union[str, Path]) -> pd.DataFrame:
    """finance_data.csv를 로드하고 필수 컬럼 및 비어 있지 않음을 검증한다."""
    # [1차]: 문자열 또는 Path 입력을 일관된 Path 객체로 변환합니다.
    # [2차]: 글자로 들어온 파일 주소를 전용 경로 객체로 바꿉니다.
    path = Path(csv_path)
    # [1차]: 파일이 존재하지 않으면 명확한 안내 메시지와 함께 FileNotFoundError를 발생시킵니다.
    # [2차]: 창고에 파일이 없으면 "먼저 data_gen.py를 실행하세요"라고 친절하게 알려 줍니다.
    if not path.exists():
        raise FileNotFoundError(
            f"데이터 파일을 찾을 수 없습니다: {path}. 먼저 'python data_gen.py'를 실행하세요."
        )

    # [1차]: pandas.read_csv로 CSV 파일을 메모리 DataFrame으로 읽어 들입니다.
    # [2차]: 엑셀 명단을 펼쳐 작업대 위에 올려놓습니다.
    df = pd.read_csv(path)
    # [1차]: 행이 0개인 빈 DataFrame이면 ValueError를 발생시켜 비정상 학습을 사전 차단합니다.
    # [2차]: 고객이 한 명도 없는 빈 파일이면 즉시 경고를 울리고 작업을 멈춥니다.
    if df.empty:
        raise ValueError("로드된 데이터프레임이 비어 있습니다.")

    # [1차]: REQUIRED_COLUMNS 중 DataFrame에 누락된 컬럼 목록을 리스트 컴프리헨션으로 찾습니다.
    # [2차]: 8개 필수 항목 중 빠진 열이 있는지 체크리스트와 대조합니다.
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    # [1차]: 누락 컬럼이 하나라도 있으면 누락 목록을 담아 ValueError를 발생시킵니다.
    # [2차]: 빠진 항목이 있으면 어떤 열이 없는지 정확히 알려 주고 멈춥니다.
    if missing_cols:
        raise ValueError(f"필수 컬럼이 누락되었습니다: {missing_cols}")

    # [1차]: 검증을 통과한 DataFrame을 반환합니다.
    # [2차]: 검문을 통과한 깨끗한 고객 명단을 넘겨줍니다.
    return df


# [1차]: 연체 여부(is_overdue) 비율을 보존하는 Stratified 8:2 분할을 수행해 DatasetSplit을 반환합니다.
# [2차]: 전체 1만 명을 공부용 8천 명과 시험용 2천 명으로 나누되, 두 쪽 다 연체율 12%가 똑같게 배분합니다.
def split_dataset(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> DatasetSplit:
    """연체 여부(is_overdue) 기준 계층적(Stratified) 8:2 분할을 수행한다."""
    # [1차]: test_size가 (0, 1) 개구간을 벗어나면 ValueError로 잘못된 설정을 방어합니다.
    # [2차]: 시험지 비율이 0% 이하이거나 100% 이상인 말이 안 되는 입력을 막습니다.
    if not (0.0 < test_size < 1.0):
        raise ValueError(f"test_size는 0과 1 사이여야 합니다. 입력값: {test_size}")

    # [1차]: 입력 피처 6개(X), 회귀 정답(y_reg), 정수형 분류 정답(y_clf)을 분리 복사합니다.
    # [2차]: 문제지(X)와 회귀 정답지(신용점수), 분류 정답지(연체여부)를 깔끔하게 갈라놓습니다.
    X = df[RAW_FEATURE_COLS].copy()
    y_reg = df[TARGET_REG].copy()
    y_clf = df[TARGET_CLF].astype(int).copy()

    # [1차]: 각 클래스가 최소 2건 이상일 때만 stratify=y_clf를 활성화하여 극소형 테스트 데이터 오류를 방지합니다.
    # [2차]: 정상/연체 그룹이 모두 최소 2명 이상일 때만 비율 맞춤 분할을 켜서 안전하게 처리합니다.
    stratify_target = y_clf if y_clf.nunique() >= 2 and y_clf.value_counts().min() >= 2 else None

    # [1차]: train_test_split으로 X, y_reg, y_clf를 동일한 인덱스로 동시 분할합니다.
    # [2차]: 문제지와 두 정답지가 어긋나지 않도록 같은 번호표로 한 번에 8:2 절단합니다.
    (
        X_train,
        X_test,
        y_reg_train,
        y_reg_test,
        y_clf_train,
        y_clf_test,
    ) = train_test_split(
        X,
        y_reg,
        y_clf,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_target,
    )

    # [1차]: 분할된 모든 DataFrame/Series의 인덱스를 0부터 재정렬해 DatasetSplit에 담아 반환합니다.
    # [2차]: 잘린 두 묶음에 각각 0번부터 새 번호표를 붙인 뒤 6칸 서류 가방에 담아 돌려줍니다.
    return DatasetSplit(
        X_train=X_train.reset_index(drop=True),
        X_test=X_test.reset_index(drop=True),
        y_reg_train=y_reg_train.reset_index(drop=True),
        y_reg_test=y_reg_test.reset_index(drop=True),
        y_clf_train=y_clf_train.reset_index(drop=True),
        y_clf_test=y_clf_test.reset_index(drop=True),
    )


# [1차]: AgeGroupFeatureAdder + ColumnTransformer(수치형 대치/스케일링 + 범주형 대치/원핫) Pipeline을 생성합니다.
# [2차]: 원시 고객 데이터가 들어가면 빈칸 메우기·단위 통일·글자 변환이 한 번에 끝나는 자동 전처리 공장을 조립합니다.
def build_preprocessor(
    numeric_features: List[str] = None,
    categorical_features: List[str] = None,
) -> Pipeline:
    """수치형(대치+스케일링)과 범주형(대치+원핫인코딩)을 통합한 전처리 Pipeline을 생성한다."""
    # [1차]: 인자가 None이면 config의 기본 수치형/범주형 컬럼 리스트를 복사 사용합니다.
    # [2차]: 별도 목록을 안 주면 기본 6개 숫자 열과 연령대 1개 범주 열을 사용합니다.
    num_cols = list(numeric_features) if numeric_features is not None else list(NUMERIC_FEATURES)
    cat_cols = (
        list(categorical_features)
        if categorical_features is not None
        else list(CATEGORICAL_FEATURES)
    )

    # [1차]: 수치형 컬럼용 서브 파이프라인: 중앙값 대치 후 평균 0·표준편차 1 표준화를 순차 적용합니다.
    # [2차]: 숫자 라인에서는 빈칸을 중앙값으로 채우고 연봉(5000)과 부채비율(0.5)의 체급을 똑같이 맞춥니다.
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    # [1차]: 범주형 컬럼용 서브 파이프라인: 최빈값 대치 후 미지 범주 무시(handle_unknown='ignore') 원핫 인코딩합니다.
    # [2차]: 글자 라인에서는 빈칸을 가장 흔한 연령대로 채우고 '20s~60s+'를 0과 1 전구 스위치로 바꿉니다.
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    # [1차]: 수치형과 범주형 파이프라인을 지정 컬럼에 병렬 적용하고 나머지 컬럼은 제외(drop)합니다.
    # [2차]: 숫자 라인과 글자 라인을 동시에 돌린 뒤 결과표를 옆으로 나란히 이어 붙입니다.
    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols),
        ],
        remainder="drop",
    )

    # [1차]: 연령대 파생 변환기 뒤에 ColumnTransformer를 연결해 단일 전처리 Pipeline으로 묶습니다.
    # [2차]: 연령대 라벨 기계와 분기 컨베이어를 하나의 일체형 라인으로 결합합니다.
    preprocessing_pipeline = Pipeline(
        steps=[
            ("age_group_adder", AgeGroupFeatureAdder()),
            ("column_transformer", column_transformer),
        ]
    )
    # [1차]: 미학습 상태의 전처리 Pipeline 객체를 반환합니다(반드시 Train Set에서만 fit).
    # [2차]: 조립이 끝난 새 전처리 기계를 반환합니다(학습 시점에만 Train으로 세팅됩니다).
    return preprocessing_pipeline


# [1차]: 학습된 전처리 Pipeline의 ColumnTransformer에서 출력 피처명을 꺼내 접두어(num__/cat__)를 제거해 반환합니다.
# [2차]: 전처리를 거쳐 새로 만들어진 열들의 이름표를 깔끔하게 정리해 계수·중요도 분석에 쓸 수 있게 합니다.
def get_transformed_feature_names(fitted_preprocessor: Pipeline) -> List[str]:
    """학습된 전처리 파이프라인으로부터 최종 출력 피처 이름 목록을 추출한다."""
    # [1차]: named_steps 딕셔너리에서 학습된 ColumnTransformer 인스턴스를 가져옵니다.
    # [2차]: 파이프라인 안에서 분기 컨베이어 부품을 꺼내 봅니다.
    col_transformer = fitted_preprocessor.named_steps["column_transformer"]
    # [1차]: get_feature_names_out()으로 변환 후 생성된 전체 컬럼명 배열을 조회합니다.
    # [2차]: 컨베이어 출구로 나오는 모든 열의 원본 이름표를 읽어 옵니다.
    raw_names = col_transformer.get_feature_names_out()
    # [1차]: 가독성을 위해 'num__', 'cat__' 접두어를 제거한 깔끔한 피처명 리스트를 만듭니다.
    # [2차]: 이름 앞의 공장 라인 꼬리표(num__, cat__)를 떼어 내 보기 좋게 다듬습니다.
    cleaned_names: List[str] = []
    for name in raw_names:
        cleaned = name.replace("num__", "").replace("cat__", "")
        cleaned_names.append(cleaned)
    # [1차]: 정리된 출력 피처명 리스트를 반환합니다.
    # [2차]: 깔끔해진 피처 이름표 목록을 돌려줍니다.
    return cleaned_names
