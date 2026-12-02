"""프로젝트 전역 상수, 하이퍼파라미터 후보, 경로 및 Matplotlib 폰트 설정 모듈."""

# [1차]: 운영체제에 독립적인 파일 경로 처리를 위해 pathlib.Path를 불러옵니다.
# [2차]: 윈도우의 '\'와 맥의 '/' 경로 차이를 알아서 맞춰 주는 만능 주소록 도구입니다.
from pathlib import Path
# [1차]: 정적 타입 힌트(Dict, List)를 명시하기 위해 typing 모듈을 불러옵니다.
# [2차]: 변수에 어떤 종류의 상자가 들어갈지 미리 이름표를 붙여 두는 도구입니다.
from typing import Dict, List

# [1차]: 차트 렌더링 백엔드와 전역 스타일 설정을 위해 matplotlib을 불러옵니다.
# [2차]: 파이썬의 도화지와 붓을 관리하는 핵심 그림 라이브러리입니다.
import matplotlib
# [1차]: 시스템에 설치된 폰트 목록을 조회하기 위해 font_manager를 fm으로 불러옵니다.
# [2차]: 내 컴퓨터에 어떤 한글 글꼴이 깔려 있는지 찾아보는 글꼴 탐지기입니다.
import matplotlib.font_manager as fm


# [1차]: 현재 파일(__file__)의 상위-상위 디렉터리(저장소 루트) 절대 경로를 계산합니다.
# [2차]: 프로젝트의 본사 주소(루트 폴더)를 자동으로 찾아 기준점으로 삼습니다.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
# [1차]: 기본 입력 데이터 파일(finance_data.csv)의 전체 경로를 조합합니다.
# [2차]: 본사 폴더 바로 아래에 있는 고객 명단 파일의 기본 위치입니다.
DEFAULT_DATA_PATH = PROJECT_ROOT / "finance_data.csv"
# [1차]: 모델 실행 결과 차트와 요약 JSON이 저장될 outputs 폴더 경로입니다.
# [2차]: 완성된 성적표와 그래프들을 모아 둘 결과물 보관함 주소입니다.
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
# [1차]: 아키텍처 및 학습 다이어그램 PNG가 저장될 diagrams 폴더 경로입니다.
# [2차]: 설계도와 개념 그림들을 보관할 화랑 폴더 주소입니다.
DEFAULT_DIAGRAM_DIR = PROJECT_ROOT / "diagrams"

# [1차]: 모든 분할·모델·교차검증의 재현성을 보장하는 고정 난수 시드 상수입니다.
# [2차]: 누가 언제 실행해도 똑같은 결과가 나오게 묶어 두는 마법의 고정 번호 42입니다.
RANDOM_STATE: int = 42
# [1차]: 전체 데이터 중 테스트 셋으로 떼어낼 비율(20%)을 정의합니다.
# [2차]: 전체 문제집 중 20%는 끝까지 숨겨 둘 실전 시험지로 따로 빼놓습니다.
TEST_SIZE: float = 0.2
# [1차]: 교차 검증(Cross-Validation) 시 데이터를 나눌 폴드 수(5개)를 정의합니다.
# [2차]: 공부용 문제집을 5등분해 번갈아 가며 5번 모의고사를 치르겠다는 규칙입니다.
CV_FOLDS: int = 5

# [1차]: 입력 데이터에서 모델 학습에 사용할 원시 6개 피처 컬럼 목록입니다.
# [2차]: 고객을 평가할 때 들여다볼 6가지 심사 항목 이름표 목록입니다.
RAW_FEATURE_COLS: List[str] = [
    "age",
    "annual_income",
    "spending_score",
    "debt_ratio",
    "credit_card_count",
    "overdue_count_6m",
]

# [1차]: 수치형 전처리 파이프라인(대치+스케일링)에 전달할 컬럼 리스트를 복사 생성합니다.
# [2차]: 숫자로 계산해야 하는 6개 항목을 따로 명단에 적어 둡니다.
NUMERIC_FEATURES: List[str] = list(RAW_FEATURE_COLS)
# [1차]: 범주형 전처리 파이프라인(대치+원핫인코딩)에 전달할 파생 범주 컬럼 리스트입니다.
# [2차]: 20대·30대처럼 글자 그룹으로 묶인 항목을 따로 분류해 둡니다.
CATEGORICAL_FEATURES: List[str] = ["age_group"]

# [1차]: 회귀 문제의 정답 타겟 컬럼명(신용 점수)을 상수로 정의합니다.
# [2차]: 회귀 모델이 맞혀야 할 정답지 제목('신용 점수')입니다.
TARGET_REG: str = "credit_score"
# [1차]: 분류 문제의 정답 타겟 컬럼명(연체 여부)을 상수로 정의합니다.
# [2차]: 분류 모델이 맞혀야 할 정답지 제목('연체 여부')입니다.
TARGET_CLF: str = "is_overdue"

# [1차]: CSV 로드 시 반드시 존재해야 하는 전체 8개 필수 컬럼 리스트를 결합합니다.
# [2차]: 엑셀 파일에 빠진 열이 없는지 검사할 8칸 체크리스트입니다.
REQUIRED_COLUMNS: List[str] = RAW_FEATURE_COLS + [TARGET_REG, TARGET_CLF]

# [1차]: Ridge와 Lasso의 규제 강도(Alpha)별 계수 변화 실험에 쓸 5단계 후보 리스트입니다.
# [2차]: 모델에게 채울 안전벨트(벌금) 강도를 아주 약함(0.01)부터 매우 강함(100)까지 5단계로 정합니다.
ALPHA_GRID: List[float] = [0.01, 0.1, 1.0, 10.0, 100.0]

# [1차]: RandomForest GridSearchCV 탐색용 하이퍼파라미터 격자(2x3x3x2=36조합 <= 100)입니다.
# [2차]: 숲의 나무 수·깊이·가지치기 기준을 조합해 36가지 후보 중 최강 팀을 고르는 후보표입니다.
RF_PARAM_GRID: Dict[str, List] = {
    "model__n_estimators": [50, 100],
    "model__max_depth": [6, 12, None],
    "model__min_samples_split": [2, 5, 10],
    "model__min_samples_leaf": [1, 3],
}


# [1차]: OS에 설치된 한글 폰트를 탐색해 Matplotlib rcParams에 적용하고 선택된 폰트명을 반환합니다.
# [2차]: 그래프 속 한글이 네모(□□□)로 깨지지 않게 컴퓨터에서 가장 예쁜 한글 글꼴을 자동으로 고릅니다.
def configure_korean_font() -> str:
    """운영체제에 설치된 한글 폰트를 탐색해 Matplotlib 전역 설정에 적용한다."""
    # [1차]: GUI 창을 띄우지 않고 이미지 파일로만 안전하게 렌더링하는 'Agg' 백엔드를 선택합니다.
    # [2차]: 모니터 창을 팝업으로 띄우지 않고 뒤에서 조용히 사진 파일만 인화하도록 설정합니다.
    matplotlib.use("Agg")
    # [1차]: 시스템에 등록된 모든 TrueType 폰트 이름을 집합(set)으로 수집합니다.
    # [2차]: 내 컴퓨터 글꼴 서랍에 들어 있는 폰트 이름들을 한눈에 찾을 수 있게 모읍니다.
    available_fonts = {font.name for font in fm.fontManager.ttflist}
    # [1차]: Windows/Linux/macOS 순으로 우선 사용할 한글 지원 폰트 후보 목록입니다.
    # [2차]: 1순위 맑은 고딕, 2순위 나눔고딕 순서대로 선호 글꼴 순위표를 적습니다.
    preferred_fonts = [
        "Malgun Gothic",
        "NanumGothic",
        "NanumSquare",
        "AppleGothic",
        "DejaVu Sans",
    ]
    # [1차]: 후보 중 아무것도 없을 때 사용할 기본 안전 폰트를 지정합니다.
    # [2차]: 한글 글꼴이 하나도 없더라도 프로그램이 멈추지 않게 기본 영문 글꼴을 예비로 둡니다.
    selected_font = "DejaVu Sans"
    # [1차]: 우선순위 목록을 순회하며 설치된 첫 번째 폰트를 찾으면 즉시 루프를 종료합니다.
    # [2차]: 1순위부터 서랍을 열어 보고 발견하자마자 그 글꼴을 집어 듭니다.
    for font_name in preferred_fonts:
        if font_name in available_fonts:
            selected_font = font_name
            break

    # [1차]: 선택된 폰트를 Matplotlib 기본 글꼴로 등록합니다.
    # [2차]: 앞으로 그리는 모든 그래프의 기본 서체를 방금 고른 한글 글꼴로 통일합니다.
    matplotlib.rcParams["font.family"] = selected_font
    # [1차]: 한글 폰트에서 음수 기호(-)가 깨지는 현상을 막기 위해 ASCII 하이픈을 사용하도록 설정합니다.
    # [2차]: 축에 마이너스(-50) 숫자가 네모로 깨지지 않게 일반 빼기 기호를 쓰도록 보호합니다.
    matplotlib.rcParams["axes.unicode_minus"] = False
    # [1차]: 수식/지수 표기 렌더링 시 글리프 누락을 방지하기 위해 dejavusans 수학 폰트셋을 지정합니다.
    # [2차]: 10의 제곱 같은 수학 기호도 경고 없이 깔끔하게 그려지도록 전용 수학 서체를 연결합니다.
    matplotlib.rcParams["mathtext.fontset"] = "dejavusans"
    # [1차]: 최종 선택된 폰트 이름 문자열을 호출자에게 반환합니다.
    # [2차]: 어떤 글꼴이 선택됐는지 알려 주며 작업을 마칩니다.
    return selected_font
