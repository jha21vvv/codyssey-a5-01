"""회귀 규제 계수 경로, 혼동 행렬, ROC-AUC 곡선, 특징 중요도 시각화 저장 모듈."""

# [1차]: 저장 파일 경로 생성과 디렉터리 관리를 위해 pathlib.Path를 불러옵니다.
# [2차]: 차트 이미지를 저장할 폴더와 파일 주소를 깔끔하게 다루는 도구입니다.
from pathlib import Path
# [1차]: 타입 힌트(Dict, List)를 명시하기 위해 typing 모듈을 불러옵니다.
# [2차]: 함수에 어떤 종류의 자료가 들어오는지 안내표를 달아 두는 도구입니다.
from typing import Dict, List

# [1차]: 그래프 도화지 생성 및 이미지 저장을 위해 matplotlib.pyplot을 불러옵니다.
# [2차]: 파이썬에서 선·막대·곡선 그래프를 그리는 핵심 붓 도구입니다.
import matplotlib.pyplot as plt
# [1차]: 혼동 행렬 배열 변환을 위해 numpy를 불러옵니다.
# [2차]: 2x2 숫자 표를 행렬 형태로 다루기 위한 수학 도구입니다.
import numpy as np
# [1차]: Alpha 계수 테이블과 특징 중요도 DataFrame을 다루기 위해 pandas를 불러옵니다.
# [2차]: 표에 담긴 숫자를 꺼내 그래프에 그려 넣기 위한 도구입니다.
import pandas as pd
# [1차]: 혼동 행렬 히트맵을 보기 좋게 렌더링하기 위해 seaborn을 불러옵니다.
# [2차]: 숫자 표에 색상 농도를 입혀 한눈에 들어오게 꾸며 주는 인포그래픽 도구입니다.
import seaborn as sns
# [1차]: 임계값 변화에 따른 FPR/TPR 좌표를 계산하기 위해 roc_curve를 불러옵니다.
# [2차]: ROC 곡선을 그릴 수 있게 X축(오탐률)과 Y축(탐지율) 점들을 뽑아 주는 도구입니다.
from sklearn.metrics import roc_curve

# [1차]: 한글 폰트 자동 설정 함수를 src.config에서 불러옵니다.
# [2차]: 그래프 제목의 한글이 깨지지 않게 글꼴을 먼저 세팅하는 도우미입니다.
from src.config import configure_korean_font


# [1차]: Ridge(L2)와 Lasso(L1)의 Alpha별 계수 변화 DataFrame을 좌우 2패널 선 그래프로 저장합니다.
# [2차]: 벌금(Alpha)이 세질수록 두 규제 모델이 각 변수의 가중치를 어떻게 줄이는지 나란히 그려 비교합니다.
def plot_alpha_coefficient_paths(
    ridge_df: pd.DataFrame,
    lasso_df: pd.DataFrame,
    save_path: Path,
) -> Path:
    """Ridge(L2)와 Lasso(L1)의 Alpha 변화에 따른 회귀 계수 변화 그래프를 저장한다."""
    # [1차]: 한글 폰트와 Agg 백엔드를 설정하고 저장 폴더가 없으면 자동 생성합니다.
    # [2차]: 한글 붓을 준비하고 그림을 넣을 액자 폴더가 없으면 먼저 만들어 둡니다.
    configure_korean_font()
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # [1차]: 1행 2열(가로 14 x 세로 5.5 인치, 150 DPI) 서브플롯 도화지를 생성합니다.
    # [2차]: 왼쪽은 Ridge, 오른쪽은 Lasso를 나란히 그릴 넓은 도화지 2칸을 펼칩니다.
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=150)

    # [1차]: Ridge의 각 피처 컬럼을 로그 X축(Alpha)에 대해 마커가 있는 선 그래프로 그립니다.
    # [2차]: 왼쪽 도화지에 6개 변수의 가중치 변화 궤적을 색깔별 선으로 그려 넣습니다.
    for col in ridge_df.columns:
        axes[0].plot(
            ridge_df.index,
            ridge_df[col],
            marker="o",
            linewidth=2.0,
            label=col,
        )
    # [1차]: Alpha 축을 로그 스케일로 설정하고 명시적 눈금 라벨로 음수 지수 글리프 경고를 방지합니다.
    # [2차]: 0.01에서 100까지 10배씩 커지는 눈금을 보기 좋게 간격을 맞춰 표시합니다.
    axes[0].set_xscale("log")
    axes[0].set_xticks(ridge_df.index)
    axes[0].set_xticklabels([str(a) for a in ridge_df.index])
    # [1차]: 계수 0 기준선을 점선으로 추가하고 제목·축 라벨·격자·범례를 꾸밉니다.
    # [2차]: 가중치가 0이 되는 기준선을 긋고 제목과 안내표(범례)를 깔끔하게 붙입니다.
    axes[0].axhline(0.0, color="#666666", linestyle="--", linewidth=1.0)
    axes[0].set_title("Ridge (L2 규제) Alpha별 회귀 계수 변화", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("규제 강도 Alpha (로그 스케일)", fontsize=10)
    axes[0].set_ylabel("표준화 회귀 계수 (Weight)", fontsize=10)
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend(fontsize=8.5, loc="best")

    # [1차]: 오른쪽 패널에 Lasso의 각 피처 계수 변화 궤적을 사각 마커 선으로 그립니다.
    # [2차]: 오른쪽 도화지에 Lasso가 잡음 변수를 0으로 꺼버리는 모습을 선으로 그립니다.
    for col in lasso_df.columns:
        axes[1].plot(
            lasso_df.index,
            lasso_df[col],
            marker="s",
            linewidth=2.0,
            label=col,
        )
    axes[1].set_xscale("log")
    axes[1].set_xticks(lasso_df.index)
    axes[1].set_xticklabels([str(a) for a in lasso_df.index])
    axes[1].axhline(0.0, color="#666666", linestyle="--", linewidth=1.0)
    axes[1].set_title("Lasso (L1 규제) Alpha별 회귀 계수 변화", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("규제 강도 Alpha (로그 스케일)", fontsize=10)
    axes[1].set_ylabel("표준화 회귀 계수 (Weight)", fontsize=10)
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend(fontsize=8.5, loc="best")

    # [1차]: 전체 제목과 여백을 정렬한 뒤 PNG 파일로 저장하고 메모리 누수 방지를 위해 Figure를 닫습니다.
    # [2차]: 큰 제목을 달아 사진 파일로 인화한 뒤 사용한 도화지를 정리합니다.
    plt.suptitle("신용 점수 회귀 모델: 규제 강도(Alpha)에 따른 피처 가중치 수축 비교", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


# [1차]: 베이스라인·균형 LR·최적 RF 3개 모델의 2x2 혼동 행렬 히트맵을 나란히 그려 저장합니다.
# [2차]: 각 모델이 정상/연체 고객을 몇 명 맞히고 몇 명 놓쳤는지 4칸 숫자 표로 나란히 비교합니다.
def plot_confusion_matrices(
    comparison_results: List[Dict[str, object]],
    save_path: Path,
) -> Path:
    """베이스라인과 주요 머신러닝 분류 모델의 Confusion Matrix 히트맵을 나란히 저장한다."""
    configure_korean_font()
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # [1차]: 비교 대상 중 핵심 대표 모델 3종을 필터링하고, 없으면 앞 3개를 기본 선택합니다.
    # [2차]: 대표 선수 3명(베이스라인, 균형 로지스틱, 랜덤포레스트)의 채점표를 골라냅니다.
    selected = [
        item
        for item in comparison_results
        if item["model_name"]
        in {
            "Rule-Based Baseline (6 Rules)",
            "LogisticRegression (Balanced)",
            "RandomForest (GridSearchCV + Balanced)",
        }
    ]
    if not selected:
        selected = comparison_results[:3]

    # [1차]: 선택된 모델 수만큼 가로 서브플롯을 생성합니다(단일 모델일 때 리스트로 래핑).
    # [2차]: 선수 인원수에 맞춰 나란히 배치할 도화지 칸을 준비합니다.
    fig, axes = plt.subplots(1, len(selected), figsize=(5.2 * len(selected), 4.6), dpi=150)
    if len(selected) == 1:
        axes = [axes]

    # [1차]: 각 서브플롯에 정수 주석(fmt='d')이 포함된 파란색 계열 seaborn 히트맵을 렌더링합니다.
    # [2차]: 숫자가 클수록 진한 파란색이 칠해지는 4칸 표를 그려 한눈에 비교하게 만듭니다.
    labels = ["정상 (0)", "연체 (1)"]
    for ax, item in zip(axes, selected):
        cm = np.array(item["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=labels,
            yticklabels=labels,
            ax=ax,
            annot_kws={"size": 12, "weight": "bold"},
        )
        ax.set_title(
            f"{item['model_name']}\n(F1={item['f1_score']:.3f}, Recall={item['recall']:.3f})",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.set_xlabel("예측값 (Predicted)", fontsize=10)
        ax.set_ylabel("실제값 (Actual)", fontsize=10)

    plt.suptitle("연체 위험 분류 모델별 Confusion Matrix 비교", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


# [1차]: 모든 분류 모델과 베이스라인의 ROC 곡선 및 범례 내 AUC 수치를 단일 그래프에 그려 저장합니다.
# [2차]: 모든 모델의 연체 탐지 실력을 한 도화지 위 곡선으로 겹쳐 그려 누가 좌상단에 제일 가까운지 비교합니다.
def plot_roc_auc_curves(
    y_test: pd.Series,
    comparison_results: List[Dict[str, object]],
    save_path: Path,
) -> Path:
    """베이스라인과 모든 분류 모델의 ROC 곡선 및 AUC 수치를 단일 그래프에 저장한다."""
    configure_korean_font()
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # [1차]: 단일 도화지와 모델 구분용 4색 팔레트를 준비합니다.
    # [2차]: 4개 모델 곡선이 헷갈리지 않게 서로 다른 4가지 색연필을 준비합니다.
    fig, ax = plt.subplots(figsize=(8.2, 6.2), dpi=150)
    palette = ["#E63946", "#457B9D", "#2A9D8F", "#1D3557"]

    # [1차]: 각 모델의 예측 확률(y_prob)로 FPR/TPR 곡선을 계산해 범례에 AUC 4자리 수치를 명시합니다.
    # [2차]: 베이스라인은 점선, ML 모델은 실선으로 그려 성능 차이를 직관적으로 대비시킵니다.
    for idx, item in enumerate(comparison_results):
        fpr, tpr, _ = roc_curve(y_test, item["y_prob"])
        auc_val = item["roc_auc"]
        color = palette[idx % len(palette)]
        linestyle = "--" if "Baseline" in str(item["model_name"]) else "-"
        ax.plot(
            fpr,
            tpr,
            color=color,
            linestyle=linestyle,
            linewidth=2.3,
            label=f"{item['model_name']} (AUC = {auc_val:.4f})",
        )

    # [1차]: 무작위 추측 기준선(대각선 AUC=0.5000)을 추가하고 축·제목·범례를 설정합니다.
    # [2차]: 동전 던지기 기준 대각선을 그어 우리 모델이 얼마나 뛰어난지 기준점을 보여 줍니다.
    ax.plot([0, 1], [0, 1], color="#999999", linestyle=":", linewidth=1.4, label="Random Guess (AUC = 0.5000)")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.04])
    ax.set_xlabel("False Positive Rate (정상 고객을 연체로 오탐한 비율)", fontsize=10.5)
    ax.set_ylabel("True Positive Rate / Recall (실제 연체 고객 탐지율)", fontsize=10.5)
    ax.set_title("베이스라인 vs 머신러닝 분류 모델 ROC-AUC 곡선 비교", fontsize=13, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower right", fontsize=9.5, frameon=True)

    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


# [1차]: 상위 top_n개 피처의 중요도를 가로 막대 그래프(barh)와 수치 라벨로 시각화해 저장합니다.
# [2차]: 모델이 연체를 가려낼 때 가장 크게 참고한 변수 순위를 한눈에 보는 가로 막대 순위표로 그립니다.
def plot_feature_importance(
    importance_df: pd.DataFrame,
    save_path: Path,
    top_n: int = 10,
) -> Path:
    """최적 Random Forest 모델의 특징 중요도(Feature Importance) 가로 막대 차트를 저장한다."""
    configure_korean_font()
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # [1차]: 상위 top_n개를 추출한 뒤 가장 중요한 변수가 맨 위에 오도록 행 순서를 역순([::-1]) 정렬합니다.
    # [2차]: 1등 변수가 그래프 맨 꼭대기에 자리 잡도록 위아래 순서를 뒤집어 줍니다.
    plot_df = importance_df.head(top_n).iloc[::-1]

    # [1차]: 가로 막대 차트를 그리고 각 막대 오른쪽 끝에 소수점 4자리 중요도 수치를 표시합니다.
    # [2차]: 막대 끝마다 정확한 기여도 점수를 적어 넣어 눈대중 없이 바로 읽을 수 있게 합니다.
    fig, ax = plt.subplots(figsize=(9.0, 5.4), dpi=150)
    bars = ax.barh(
        plot_df["feature"],
        plot_df["importance"],
        color="#2A9D8F",
        edgecolor="#1D3557",
        linewidth=0.8,
    )

    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + 0.005,
            bar.get_y() + bar.get_height() / 2.0,
            f"{width:.4f}",
            va="center",
            fontsize=9.5,
            fontweight="bold",
        )

    # [1차]: 텍스트 라벨이 잘리지 않도록 X축 상한을 최댓값의 1.18배로 여유 있게 설정합니다.
    # [2차]: 막대 오른쪽 숫자가 도화지 밖으로 삐져나가지 않게 여백을 넉넉히 확보합니다.
    ax.set_xlim(0, max(plot_df["importance"]) * 1.18)
    ax.set_xlabel("특징 중요도 (Gini Importance)", fontsize=10.5)
    ax.set_ylabel("피처명 (Feature)", fontsize=10.5)
    ax.set_title("Random Forest 앙상블 모델 특징 중요도 (Feature Importance)", fontsize=13, fontweight="bold")
    ax.grid(axis="x", linestyle=":", alpha=0.6)

    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


# [1차]: 임계값(0.05~0.95)에 따른 총 비즈니스 손실 곡선과 Precision/Recall 변화를 2패널 그래프로 저장합니다.
# [2차]: 커트라인을 옮길 때마다 은행의 예상 손실 금액과 탐지율이 어떻게 바뀌는지 한눈에 보는 비용 최적화 그래프입니다.
def plot_cost_threshold_curve(
    cost_analysis: Dict[str, object],
    save_path: Path,
) -> Path:
    """비용 행렬 기반 임계값별 총 예상 손실 곡선과 Precision/Recall 트레이드오프를 저장한다."""
    configure_korean_font()
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # [1차]: 스윕 레코드 리스트에서 X축(임계값)과 Y축(총비용·정밀도·재현율·F1) 배열을 추출합니다.
    # [2차]: 91개 커트라인 시뮬레이션 표에서 그래프를 그릴 숫자 줄들을 꺼냅니다.
    sweep = cost_analysis["sweep"]
    thresholds = [r["threshold"] for r in sweep]
    total_costs = [r["total_cost"] for r in sweep]
    precisions = [r["precision"] for r in sweep]
    recalls = [r["recall"] for r in sweep]
    f1_scores = [r["f1_score"] for r in sweep]

    opt = cost_analysis["optimal_cost_threshold"]
    default = cost_analysis["default_threshold_0_50"]
    cost_fn = cost_analysis["cost_matrix"]["cost_fn_unit_krw_10k"]
    cost_fp = cost_analysis["cost_matrix"]["cost_fp_unit_krw_10k"]

    # [1차]: 좌측(총 예상 손실 곡선)과 우측(Precision/Recall/F1 곡선) 2패널 도화지를 생성합니다.
    # [2차]: 왼쪽엔 손실 금액 그래프, 오른쪽엔 정밀도·재현율 그래프를 나란히 배치합니다.
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), dpi=150)

    axes[0].plot(thresholds, total_costs, color="#1D3557", linewidth=2.4, label="총 예상 손실 (FN*500 + FP*50)")
    axes[0].axvline(default["threshold"], color="#7F8C8D", linestyle="--", linewidth=1.6, label=f"기본 임계값 0.50 (손실 {default['total_cost']:,.0f}만 원)")
    axes[0].axvline(opt["threshold"], color="#E63946", linestyle="-", linewidth=2.0, label=f"최적 임계값 {opt['threshold']:.2f} (손실 {opt['total_cost']:,.0f}만 원)")
    axes[0].scatter([opt["threshold"]], [opt["total_cost"]], color="#E63946", s=70, zorder=5)
    axes[0].set_title(
        f"비용 기반 임계값 최적화 (FN={cost_fn:.0f}만 원 vs FP={cost_fp:.0f}만 원)",
        fontsize=11.5,
        fontweight="bold",
    )
    axes[0].set_xlabel("분류 임계값 (Threshold)", fontsize=10)
    axes[0].set_ylabel("총 예상 손실 비용 (단위: 만 원)", fontsize=10)
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend(fontsize=8.8, loc="upper left")

    axes[1].plot(thresholds, precisions, color="#2A9D8F", linewidth=2.1, label="Precision (정밀도)")
    axes[1].plot(thresholds, recalls, color="#E76F51", linewidth=2.1, label="Recall (재현율)")
    axes[1].plot(thresholds, f1_scores, color="#264653", linewidth=2.1, linestyle="-.", label="F1-Score")
    axes[1].axvline(opt["threshold"], color="#E63946", linestyle="--", linewidth=1.6, label=f"비용 최적 임계값 ({opt['threshold']:.2f})")
    axes[1].set_title("임계값 변화에 따른 Precision / Recall / F1 트레이드오프", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("분류 임계값 (Threshold)", fontsize=10)
    axes[1].set_ylabel("지표 값 (0 ~ 1)", fontsize=10)
    axes[1].set_ylim(-0.02, 1.05)
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend(fontsize=8.8, loc="best")

    plt.suptitle("비즈니스 비용 행렬 기반 연체 분류 임계값 조정 분석 (RandomForest)", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path
