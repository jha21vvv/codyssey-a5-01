"""프로젝트 전역 상수, 하이퍼파라미터 후보, 경로 및 Matplotlib 폰트 설정 모듈."""

from pathlib import Path
from typing import Dict, List

import matplotlib
import matplotlib.font_manager as fm


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "finance_data.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
DEFAULT_DIAGRAM_DIR = PROJECT_ROOT / "diagrams"

RANDOM_STATE: int = 42
TEST_SIZE: float = 0.2
CV_FOLDS: int = 5

RAW_FEATURE_COLS: List[str] = [
    "age",
    "annual_income",
    "spending_score",
    "debt_ratio",
    "credit_card_count",
    "overdue_count_6m",
]

NUMERIC_FEATURES: List[str] = list(RAW_FEATURE_COLS)
CATEGORICAL_FEATURES: List[str] = ["age_group"]

TARGET_REG: str = "credit_score"
TARGET_CLF: str = "is_overdue"

REQUIRED_COLUMNS: List[str] = RAW_FEATURE_COLS + [TARGET_REG, TARGET_CLF]

ALPHA_GRID: List[float] = [0.01, 0.1, 1.0, 10.0, 100.0]

RF_PARAM_GRID: Dict[str, List] = {
    "model__n_estimators": [50, 100],
    "model__max_depth": [6, 12, None],
    "model__min_samples_split": [2, 5, 10],
    "model__min_samples_leaf": [1, 3],
}


def configure_korean_font() -> str:
    """운영체제에 설치된 한글 폰트를 탐색해 Matplotlib 전역 설정에 적용한다."""
    matplotlib.use("Agg")
    available_fonts = {font.name for font in fm.fontManager.ttflist}
    preferred_fonts = [
        "Malgun Gothic",
        "NanumGothic",
        "NanumSquare",
        "AppleGothic",
        "DejaVu Sans",
    ]
    selected_font = "DejaVu Sans"
    for font_name in preferred_fonts:
        if font_name in available_fonts:
            selected_font = font_name
            break

    matplotlib.rcParams["font.family"] = selected_font
    matplotlib.rcParams["axes.unicode_minus"] = False
    matplotlib.rcParams["mathtext.fontset"] = "dejavusans"
    return selected_font
