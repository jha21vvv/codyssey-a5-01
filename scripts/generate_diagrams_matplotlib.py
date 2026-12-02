"""아키텍처 및 3개월 차 주니어 개념 원리 이해용 고해상도 Matplotlib 다이어그램 생성기."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from src.config import DEFAULT_DIAGRAM_DIR, configure_korean_font


def _draw_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    facecolor: str = "#EBF5FB",
    edgecolor: str = "#1F618D",
    title_color: str = "#154360",
    fontsize: int = 10,
) -> None:
    """둥근 모서리 박스와 중앙 정렬 텍스트를 그린다."""
    box = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.8,
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(
            x + w / 2,
            y + h * 0.65,
            title,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight="bold",
            color=title_color,
        )
        ax.text(
            x + w / 2,
            y + h * 0.30,
            subtitle,
            ha="center",
            va="center",
            fontsize=fontsize - 1.5,
            color="#34495E",
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight="bold",
            color=title_color,
        )


def _draw_arrow(ax, x1: float, y1: float, x2: float, y2: float, color: str = "#2C3E50") -> None:
    """두 좌표 사이에 깔끔한 화살표를 그린다."""
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.5", color=color, lw=1.8),
    )


def generate_01_architecture(out_dir: Path) -> Path:
    """01. 전체 금융 ML 파이프라인 아키텍처 다이어그램."""
    fig, ax = plt.subplots(figsize=(14, 7.2), dpi=160)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    ax.text(
        0.5,
        0.95,
        "01. 금융 신용 점수(회귀) & 연체 위험(분류) 통합 ML 파이프라인 아키텍처",
        ha="center",
        va="center",
        fontsize=14.5,
        fontweight="bold",
        color="#1B2631",
    )

    # Top row: Data -> Split -> Preprocess
    _draw_box(
        ax, 0.03, 0.72, 0.22, 0.16,
        "1. 데이터 생성 (data_gen.py)",
        "finance_data.csv (10,000건)\n6개 피처 + 2개 타겟 (연체율 12%)",
        "#FEF9E7", "#B7950B", "#7D6608",
    )
    _draw_box(
        ax, 0.30, 0.72, 0.25, 0.16,
        "2. 계층적 8:2 분할",
        "Stratified Split (random_state=42)\nTrain 8,000건 / Test 2,000건",
        "#EBF5FB", "#2471A3", "#154360",
    )
    _draw_box(
        ax, 0.61, 0.72, 0.36, 0.16,
        "3. 누수 방지 전처리 Pipeline",
        "AgeGroup 파생 + ColumnTransformer\n수치형(중앙값 대치+표준화) / 범주형(최빈값+원핫)",
        "#E8F8F5", "#148F77", "#0E6251",
    )

    _draw_arrow(ax, 0.25, 0.80, 0.30, 0.80)
    _draw_arrow(ax, 0.55, 0.80, 0.61, 0.80)

    # Middle row: 3 Branches
    _draw_box(
        ax, 0.03, 0.36, 0.28, 0.22,
        "4-A. 규칙 기반 베이스라인",
        "src/baseline.py (6개 if-else 규칙)\n누적 위험 점수 >= 2 -> 연체 판정\n(전처리 없이 원시 피처 직접 판정)",
        "#FDEDEC", "#C0392B", "#78281F",
    )
    _draw_box(
        ax, 0.36, 0.36, 0.28, 0.22,
        "4-B. 신용 점수 예측 (회귀)",
        "src/regression_models.py\nLinear / Ridge(L2) / Lasso(L1)\nAlpha=[0.01~100] 계수 수축 추적",
        "#F4ECF7", "#7D3C98", "#4A235A",
    )
    _draw_box(
        ax, 0.69, 0.36, 0.28, 0.22,
        "4-C. 연체 위험 예측 (분류)",
        "src/classification_models.py\nLR(Default/Balanced) +\nRF(Balanced + GridSearchCV 36조합)",
        "#EAFAF1", "#1E8449", "#145A32",
    )

    _draw_arrow(ax, 0.42, 0.72, 0.17, 0.58, "#C0392B")
    _draw_arrow(ax, 0.75, 0.72, 0.50, 0.58, "#7D3C98")
    _draw_arrow(ax, 0.83, 0.72, 0.83, 0.58, "#1E8449")

    # Bottom row: Evaluation & Visualization
    _draw_box(
        ax, 0.08, 0.07, 0.84, 0.18,
        "5. 통합 성능 평가 · 시각화 · 검증 리포트 (main.py / visualization.py)",
        "회귀 지표: RMSE, MAE, R² + Alpha 계수 그래프  |  분류 지표: Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix, Feature Importance\n산출물: outputs/*.png + outputs/metrics_summary.json + README.md 성능 비교표 + verify_requirements.py",
        "#F2F4F4", "#34495E", "#1C2833",
    )

    _draw_arrow(ax, 0.17, 0.36, 0.25, 0.25)
    _draw_arrow(ax, 0.50, 0.36, 0.50, 0.25)
    _draw_arrow(ax, 0.83, 0.36, 0.75, 0.25)

    save_path = out_dir / "01_ml_pipeline_architecture.png"
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


def generate_02_data_leakage(out_dir: Path) -> Path:
    """02. 데이터 누수(Data Leakage) 차단 원리 비교 다이어그램."""
    fig, ax = plt.subplots(figsize=(13.5, 6.2), dpi=160)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    ax.text(
        0.5,
        0.94,
        "02. 데이터 누수(Data Leakage) 발생 vs Pipeline 기반 원천 차단 원리",
        ha="center",
        va="center",
        fontsize=14,
        fontweight="bold",
        color="#1B2631",
    )

    # Wrong Way (Top)
    ax.add_patch(
        patches.FancyBboxPatch(
            (0.03, 0.52), 0.94, 0.34,
            boxstyle="round,pad=0.015,rounding_size=0.02",
            facecolor="#FDEDEC", edgecolor="#E74C3C", linewidth=1.8, linestyle="--",
        )
    )
    ax.text(0.05, 0.82, "[X] 잘못된 방식: 분할 전 전체 데이터로 스케일링 (시험지 미리 훔쳐보기!)", fontsize=11, fontweight="bold", color="#922B21")
    _draw_box(ax, 0.05, 0.57, 0.20, 0.19, "전체 데이터\n(10,000건)", "Train + Test 혼합", "#FFFFFF", "#C0392B", "#78281F", 9.5)
    _draw_box(ax, 0.31, 0.57, 0.26, 0.19, "전체 fit_transform()", "Test 평균/표준편차가\n전처리 기준에 오염됨!", "#FADBD8", "#C0392B", "#78281F", 9.5)
    _draw_box(ax, 0.63, 0.57, 0.31, 0.19, "8:2 분할 후 평가", "실전보다 부풀려진 가짜 고성능\n(현업 배포 시 성능 급락)", "#FFFFFF", "#C0392B", "#78281F", 9.5)
    _draw_arrow(ax, 0.25, 0.665, 0.31, 0.665, "#C0392B")
    _draw_arrow(ax, 0.57, 0.665, 0.63, 0.665, "#C0392B")

    # Right Way (Bottom)
    ax.add_patch(
        patches.FancyBboxPatch(
            (0.03, 0.07), 0.94, 0.38,
            boxstyle="round,pad=0.015,rounding_size=0.02",
            facecolor="#EAFAF1", edgecolor="#1E8449", linewidth=1.8,
        )
    )
    ax.text(0.05, 0.41, "[O] 본 프로젝트 방식: 8:2 분할 선행 + Scikit-learn Pipeline 내부 Train-Only fit", fontsize=11, fontweight="bold", color="#145A32")
    _draw_box(ax, 0.05, 0.13, 0.18, 0.22, "1. 먼저 8:2 분할", "Stratified Split\n(Test 완전 격리)", "#FFFFFF", "#1E8449", "#145A32", 9.5)
    _draw_box(ax, 0.28, 0.24, 0.28, 0.13, "Train (8,000건) -> fit_transform()", "평균·중앙값·원핫 규칙 학습", "#D4EFDF", "#1E8449", "#145A32", 9.0)
    _draw_box(ax, 0.28, 0.09, 0.28, 0.12, "Test (2,000건) -> transform() ONLY", "Train 기준으로만 변환 (fit 금지!)", "#EBF5FB", "#2471A3", "#154360", 9.0)
    _draw_box(ax, 0.62, 0.13, 0.32, 0.22, "5-Fold CV 내부 격리", "각 Fold의 4/5 Train에서만 fit,\n나머지 1/5 Val에는 transform만 수행\n-> 누수 0% 정직한 평가!", "#FFFFFF", "#1E8449", "#145A32", 9.5)
    _draw_arrow(ax, 0.23, 0.28, 0.28, 0.30, "#1E8449")
    _draw_arrow(ax, 0.23, 0.19, 0.28, 0.15, "#2471A3")
    _draw_arrow(ax, 0.56, 0.24, 0.62, 0.24, "#1E8449")

    save_path = out_dir / "02_data_leakage_prevention.png"
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


def generate_03_reg_vs_clf(out_dir: Path) -> Path:
    """03. 동일 데이터 기반 회귀 vs 분류 이중 문제 비교 다이어그램."""
    fig, ax = plt.subplots(figsize=(13.5, 6.4), dpi=160)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    ax.text(
        0.5, 0.94,
        "03. 동일 금융 고객 데이터에서 문제 유형 전환 비교 (회귀 vs 분류)",
        ha="center", va="center", fontsize=14, fontweight="bold", color="#1B2631",
    )

    _draw_box(
        ax, 0.30, 0.74, 0.40, 0.14,
        "동일한 입력 피처 X (6개 고객 변수)",
        "나이, 연소득, 소비점수, 부채비율, 카드수, 최근 6개월 연체횟수",
        "#FEF9E7", "#B7950B", "#7D6608", 10,
    )

    # Left: Regression
    ax.add_patch(
        patches.FancyBboxPatch(
            (0.04, 0.08), 0.43, 0.56,
            boxstyle="round,pad=0.015,rounding_size=0.025",
            facecolor="#F4ECF7", edgecolor="#7D3C98", linewidth=1.8,
        )
    )
    ax.text(0.255, 0.59, "회귀 (Regression): 신용 점수 예측", ha="center", fontsize=12, fontweight="bold", color="#4A235A")
    _draw_box(ax, 0.07, 0.46, 0.37, 0.10, "출력값 (Target): credit_score", "연속형 숫자 (0 ~ 1000점)", "#FFFFFF", "#7D3C98", "#4A235A", 9.5)
    _draw_box(ax, 0.07, 0.34, 0.37, 0.10, "적용 모델: Linear / Ridge(L2) / Lasso(L1)", "규제 강도 Alpha별 계수 변화 추적", "#FFFFFF", "#7D3C98", "#4A235A", 9.5)
    _draw_box(ax, 0.07, 0.22, 0.37, 0.10, "핵심 평가지표: RMSE · MAE · R²", "예측 점수와 실제 점수의 평균 오차 측정", "#FFFFFF", "#7D3C98", "#4A235A", 9.5)
    _draw_box(ax, 0.07, 0.10, 0.37, 0.10, "비즈니스 활용: 대출 금리·한도 산정", "점수가 높을수록 우대 금리 및 한도 상향", "#E8DAEF", "#7D3C98", "#4A235A", 9.5)

    # Right: Classification
    ax.add_patch(
        patches.FancyBboxPatch(
            (0.53, 0.08), 0.43, 0.56,
            boxstyle="round,pad=0.015,rounding_size=0.025",
            facecolor="#EBF5FB", edgecolor="#2471A3", linewidth=1.8,
        )
    )
    ax.text(0.745, 0.59, "분류 (Classification): 연체 위험 예측", ha="center", fontsize=12, fontweight="bold", color="#154360")
    _draw_box(ax, 0.56, 0.46, 0.37, 0.10, "출력값 (Target): is_overdue", "이진 범주 (0: 정상 / 1: 연체) + 확률 [0~1]", "#FFFFFF", "#2471A3", "#154360", 9.5)
    _draw_box(ax, 0.56, 0.34, 0.37, 0.10, "적용 모델: Baseline / Balanced LR / RF+Grid", "class_weight='balanced'로 12% 불균형 극복", "#FFFFFF", "#2471A3", "#154360", 9.5)
    _draw_box(ax, 0.56, 0.22, 0.37, 0.10, "핵심 평가지표: F1 · Recall · ROC-AUC", "정확도 함정 탈출 -> 연체 고객 탐지력 측정", "#FFFFFF", "#2471A3", "#154360", 9.5)
    _draw_box(ax, 0.56, 0.10, 0.37, 0.10, "비즈니스 활용: 대출 승인 / 보류 / 거절", "연체 확률 임계값 기반 리스크 심사 결정", "#D6EAF8", "#2471A3", "#154360", 9.5)

    _draw_arrow(ax, 0.42, 0.74, 0.26, 0.64, "#7D3C98")
    _draw_arrow(ax, 0.58, 0.74, 0.74, 0.64, "#2471A3")

    save_path = out_dir / "03_regression_vs_classification.png"
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


def generate_04_imbalance_and_regularization(out_dir: Path) -> Path:
    """04. 불균형 가중치(class_weight) & 규제(L1/L2) 동작 원리 도해."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=160)

    # Left panel: class_weight='balanced'
    ax1 = axes[0]
    categories = ["정상 고객 (0)\n87.99% (8,799건)", "연체 고객 (1)\n12.01% (1,201건)"]
    raw_weights = [1.0, 1.0]
    balanced_weights = [10000 / (2 * 8799), 10000 / (2 * 1201)]
    x = np.arange(len(categories))
    width = 0.34

    b1 = ax1.bar(x - width / 2, raw_weights, width, label="기본 가중치 (Default: 1 : 1)", color="#AEB6BF", edgecolor="#566573")
    b2 = ax1.bar(x + width / 2, balanced_weights, width, label="균형 가중치 (class_weight='balanced')", color="#2A9D8F", edgecolor="#145A32")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.12, f"{h:.2f}x", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(categories, fontsize=9.5)
    ax1.set_ylim(0, 5.2)
    ax1.set_ylabel("오답 1건당 모델이 받는 벌점 배수", fontsize=10)
    ax1.set_title("A. 데이터 불균형 처리 원리 (class_weight='balanced')\n소수 클래스(연체)를 놓치면 약 7.3배 더 큰 벌점 부여!", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", linestyle=":", alpha=0.6)
    ax1.legend(loc="upper left", fontsize=8.8)

    # Right panel: L2 (Ridge) vs L1 (Lasso) conceptual shrinkage
    ax2 = axes[1]
    alphas = np.logspace(-2, 2, 50)
    ridge_useful = 60 / (1 + 0.008 * alphas)
    ridge_noise = 4 / (1 + 0.05 * alphas)
    lasso_useful = np.maximum(60 - 0.35 * alphas, 0)
    lasso_noise = np.maximum(4 - 2.5 * alphas, 0)

    ax2.plot(alphas, ridge_useful, color="#2471A3", lw=2.3, label="Ridge(L2) 핵심 변수: 부드럽게 감소")
    ax2.plot(alphas, ridge_noise, color="#85C1E9", lw=2.0, linestyle="--", label="Ridge(L2) 잡음 변수: 0에 가까워지나 유지")
    ax2.plot(alphas, lasso_useful, color="#C0392B", lw=2.3, label="Lasso(L1) 핵심 변수: 직선적으로 감소")
    ax2.plot(alphas, lasso_noise, color="#F1948A", lw=2.0, linestyle="--", label="Lasso(L1) 잡음 변수: 완전히 0으로 제거!")
    ax2.set_xscale("log")
    ax2.set_xticks([0.01, 0.1, 1, 10, 100])
    ax2.set_xticklabels(["0.01", "0.1", "1", "10", "100"])
    ax2.axhline(0, color="#555555", linestyle=":", lw=1.0)
    ax2.set_xlabel("규제 강도 Alpha (로그 스케일)", fontsize=10)
    ax2.set_ylabel("회귀 계수 크기 |Weight|", fontsize=10)
    ax2.set_title("B. L2(Ridge) vs L1(Lasso) 규제 수축 원리 비교\nLasso는 불필요한 변수를 0으로 꺼버리는 특성 선택 효과!", fontsize=11, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper right", fontsize=8.2)

    plt.suptitle("04. 과적합 방어(L1/L2 규제) 및 불균형 극복(가중치 보정) 핵심 원리", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    save_path = out_dir / "04_imbalance_and_regularization.png"
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


def generate_05_cm_roc_guide(out_dir: Path) -> Path:
    """05. 3개월 차 주니어용 Confusion Matrix & ROC-AUC 해독 원리 도해."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5), dpi=160)

    # Left: 2x2 Confusion Matrix Anatomy
    ax1 = axes[0]
    ax1.set_xlim(0, 2)
    ax1.set_ylim(0, 2)
    ax1.axis("off")
    ax1.set_title("A. 혼동 행렬(Confusion Matrix) 4칸 해독법", fontsize=11.5, fontweight="bold", pad=12)

    cells = [
        (0, 1, "#D4EFDF", "#1E8449", "TN (정상 -> 정상)", "정상 고객을 안전하게\n대출 승인 (정답!)"),
        (1, 1, "#FCF3CF", "#B7950B", "FP (정상 -> 연체 오탐)", "우량 고객을 거절함\n(영업 기회 손실)"),
        (0, 0, "#FADBD8", "#C0392B", "FN (연체 -> 정상 놓침!)", "연체 위험 고객에게 대출!\n(은행 최대 금전 손실!)"),
        (1, 0, "#D6EAF8", "#1F618D", "TP (연체 -> 연체 적중)", "연체 위험 고객을 정확히\n사전 차단 (정답!)"),
    ]
    for cx, cy, fc, ec, title, desc in cells:
        ax1.add_patch(
            patches.FancyBboxPatch(
                (cx + 0.05, cy + 0.05), 0.90, 0.90,
                boxstyle="round,pad=0.02,rounding_size=0.06",
                facecolor=fc, edgecolor=ec, linewidth=2.0,
            )
        )
        ax1.text(cx + 0.50, cy + 0.65, title, ha="center", va="center", fontsize=10, fontweight="bold", color="#1B2631")
        ax1.text(cx + 0.50, cy + 0.34, desc, ha="center", va="center", fontsize=8.8, color="#2C3E50")

    ax1.text(0.50, 2.02, "예측: 정상(0)", ha="center", fontsize=9.5, fontweight="bold")
    ax1.text(1.50, 2.02, "예측: 연체(1)", ha="center", fontsize=9.5, fontweight="bold")
    ax1.text(-0.04, 1.50, "실제\n정상(0)", ha="right", va="center", fontsize=9.5, fontweight="bold")
    ax1.text(-0.04, 0.50, "실제\n연체(1)", ha="right", va="center", fontsize=9.5, fontweight="bold")

    # Right: ROC-AUC intuitive reading
    ax2 = axes[1]
    fpr_perfect = [0, 0, 1]
    tpr_perfect = [0, 1, 1]
    fpr_good = np.linspace(0, 1, 100)
    tpr_good = np.power(fpr_good, 0.22)
    fpr_rand = [0, 1]
    tpr_rand = [0, 1]

    ax2.plot(fpr_perfect, tpr_perfect, color="#1E8449", lw=2.2, linestyle="-.", label="완벽한 모델 (AUC = 1.00)")
    ax2.plot(fpr_good, tpr_good, color="#1F618D", lw=2.6, label="우수한 ML 모델 (AUC ~ 0.90+)")
    ax2.fill_between(fpr_good, tpr_good, alpha=0.14, color="#1F618D")
    ax2.plot(fpr_rand, tpr_rand, color="#C0392B", lw=1.8, linestyle="--", label="동전 던지기 (AUC = 0.50)")

    ax2.annotate(
        "좌측 상단(0, 1)에 가까울수록\n오탐(FP)은 적고 탐지율(Recall)은 높음!",
        xy=(0.12, 0.63),
        xytext=(0.30, 0.36),
        arrowprops=dict(arrowstyle="->", color="#1F618D", lw=1.8),
        fontsize=9.2,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#EBF5FB", edgecolor="#1F618D"),
    )

    ax2.set_xlim(-0.02, 1.02)
    ax2.set_ylim(-0.02, 1.05)
    ax2.set_xlabel("FPR (정상 고객을 연체로 잘못 잡은 비율)", fontsize=9.8)
    ax2.set_ylabel("TPR / Recall (실제 연체 고객을 잡아낸 비율)", fontsize=9.8)
    ax2.set_title("B. ROC 곡선과 AUC(곡선 아래 면적) 읽는 법", fontsize=11.5, fontweight="bold", pad=12)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="lower right", fontsize=8.8)

    plt.suptitle("05. 분류 성능 핵심 지표(혼동 행렬 & ROC-AUC) 주니어 완전 해독 도해", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    save_path = out_dir / "05_confusion_matrix_roc_guide.png"
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


def generate_06_rf_gridsearch(out_dir: Path) -> Path:
    """06. Random Forest 앙상블 다수결 & 5-Fold GridSearchCV 동작 원리 도해."""
    fig, ax = plt.subplots(figsize=(13.5, 6.0), dpi=160)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    ax.text(
        0.5, 0.94,
        "06. Random Forest 앙상블 다수결 + 5-Fold Stratified GridSearchCV 원리",
        ha="center", va="center", fontsize=14, fontweight="bold", color="#1B2631",
    )

    # Left half: Random Forest Ensemble
    ax.add_patch(
        patches.FancyBboxPatch(
            (0.03, 0.08), 0.44, 0.78,
            boxstyle="round,pad=0.015,rounding_size=0.025",
            facecolor="#EAFAF1", edgecolor="#1E8449", linewidth=1.8,
        )
    )
    ax.text(0.25, 0.81, "A. Random Forest (결정나무 100그루의 집단지성)", ha="center", fontsize=11, fontweight="bold", color="#145A32")
    _draw_box(ax, 0.10, 0.65, 0.30, 0.11, "신규 대출 신청 고객 데이터", "소득 2,800만 / 부채 0.78 / 연체 2회", "#FFFFFF", "#1E8449", "#145A32", 9.0)
    _draw_box(ax, 0.05, 0.41, 0.12, 0.15, "나무 #1", "연체(1)\n확률 0.82", "#D4EFDF", "#1E8449", "#145A32", 8.8)
    _draw_box(ax, 0.19, 0.41, 0.12, 0.15, "나무 #2", "연체(1)\n확률 0.76", "#D4EFDF", "#1E8449", "#145A32", 8.8)
    _draw_box(ax, 0.33, 0.41, 0.12, 0.15, "나무 #N", "정상(0)\n확률 0.35", "#FCF3CF", "#B7950B", "#7D6608", 8.8)
    _draw_box(ax, 0.08, 0.14, 0.34, 0.16, "확률 평균 & 다수결 최종 판정", "단일 나무의 편향을 상쇄!\n안정적 연체 확률 출력 -> 연체 위험 경고", "#FFFFFF", "#145A32", "#145A32", 9.2)

    _draw_arrow(ax, 0.18, 0.65, 0.11, 0.56, "#1E8449")
    _draw_arrow(ax, 0.25, 0.65, 0.25, 0.56, "#1E8449")
    _draw_arrow(ax, 0.32, 0.65, 0.39, 0.56, "#1E8449")
    _draw_arrow(ax, 0.11, 0.41, 0.18, 0.30, "#1E8449")
    _draw_arrow(ax, 0.25, 0.41, 0.25, 0.30, "#1E8449")
    _draw_arrow(ax, 0.39, 0.41, 0.32, 0.30, "#1E8449")

    # Right half: 5-Fold Stratified GridSearchCV
    ax.add_patch(
        patches.FancyBboxPatch(
            (0.51, 0.08), 0.46, 0.78,
            boxstyle="round,pad=0.015,rounding_size=0.025",
            facecolor="#EBF5FB", edgecolor="#2471A3", linewidth=1.8,
        )
    )
    ax.text(0.74, 0.81, "B. 5-Fold Stratified GridSearchCV (36개 조합 자동 탐색)", ha="center", fontsize=11, fontweight="bold", color="#154360")
    _draw_box(
        ax, 0.54, 0.63, 0.40, 0.13,
        "하이퍼파라미터 후보 격자 (총 36조합 <= 100)",
        "n_estimators(2) x max_depth(3) x min_split(3) x min_leaf(2)",
        "#FFFFFF", "#2471A3", "#154360", 8.8,
    )

    # 5-fold visual bars
    fold_y_start = 0.54
    for fold_idx in range(5):
        fy = fold_y_start - fold_idx * 0.055
        ax.text(0.54, fy + 0.018, f"Fold {fold_idx + 1}", fontsize=8.3, fontweight="bold", color="#154360")
        for block in range(5):
            bx = 0.61 + block * 0.064
            is_val = block == fold_idx
            fc = "#F5B041" if is_val else "#85C1E9"
            lbl = "Val" if is_val else "Train"
            ax.add_patch(patches.Rectangle((bx, fy), 0.058, 0.04, facecolor=fc, edgecolor="#1F618D", lw=0.9))
            ax.text(bx + 0.029, fy + 0.02, lbl, ha="center", va="center", fontsize=7.5, fontweight="bold", color="#1B2631")

    _draw_box(
        ax, 0.54, 0.12, 0.40, 0.15,
        "최고 평균 F1-Score 조합 자동 선택 & 재학습",
        "각 Fold마다 연체율 12% 비율 동일 유지(Stratified)\n최종 우승 조합으로 Train 전체 재학습(refit=True)",
        "#D6EAF8", "#1F618D", "#154360", 9.0,
    )
    _draw_arrow(ax, 0.74, 0.63, 0.74, 0.585, "#2471A3")
    _draw_arrow(ax, 0.74, 0.31, 0.74, 0.27, "#2471A3")

    save_path = out_dir / "06_random_forest_gridsearch.png"
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


def generate_07_customer_walkthrough(out_dir: Path) -> Path:
    """07. 실제 고객 1명(김철수)이 회귀·분류 파이프라인을 통과하며 가공·판정되는 전 과정 도해."""
    fig, ax = plt.subplots(figsize=(14.5, 7.6), dpi=160)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    ax.text(
        0.5, 0.955,
        "07. 고객 1명(김철수)이 회귀 · 분류 파이프라인을 통과하며 가공되고 결론이 나는 전 과정",
        ha="center", va="center", fontsize=14, fontweight="bold", color="#1B2631",
    )

    # Step 0: Raw Input
    _draw_box(
        ax, 0.03, 0.77, 0.94, 0.13,
        "STEP 0. 원시 입력 데이터 (6개 피처 그대로 입력)",
        "나이: 31세  |  연봉: 2,400만 원  |  소비점수: 75점  |  부채비율: 0.82  |  카드수: 5장  |  최근 6개월 연체: 2회",
        "#FEF9E7", "#B7950B", "#7D6608", 10,
    )

    # Step 1: AgeGroupFeatureAdder
    _draw_box(
        ax, 0.03, 0.59, 0.27, 0.13,
        "STEP 1. 파생 범주 생성",
        "AgeGroupFeatureAdder\n나이 31세 -> age_group = '30s'",
        "#EBF5FB", "#2471A3", "#154360", 9.5,
    )

    # Step 2: ColumnTransformer (2 sub-lanes)
    _draw_box(
        ax, 0.34, 0.59, 0.35, 0.13,
        "STEP 2-A. 수치형 전처리 (6개)",
        "SimpleImputer(중앙값) -> StandardScaler\n[-0.95, -1.36, +0.86, +1.10, 0.00, +2.12]",
        "#E8F8F5", "#148F77", "#0E6251", 9.2,
    )
    _draw_box(
        ax, 0.72, 0.59, 0.25, 0.13,
        "STEP 2-B. 범주형 전처리 (1개)",
        "OneHotEncoder ('30s')\n[0, 1, 0, 0, 0] (5칸 스위치)",
        "#E8F8F5", "#148F77", "#0E6251", 9.2,
    )

    _draw_arrow(ax, 0.16, 0.77, 0.16, 0.72)
    _draw_arrow(ax, 0.30, 0.655, 0.34, 0.655)
    _draw_arrow(ax, 0.69, 0.655, 0.72, 0.655)

    # Merged Vector
    _draw_box(
        ax, 0.15, 0.42, 0.70, 0.11,
        "STEP 3. 전처리 완료: 11개 숫자 벡터로 합체 (수치 6개 + 원핫 5개)",
        "[-0.95, -1.36, +0.86, +1.10, 0.00, +2.12,   0, 1, 0, 0, 0]   (동일 벡터를 두 모델에 동시 전달!)",
        "#F2F4F4", "#34495E", "#1C2833", 9.5,
    )
    _draw_arrow(ax, 0.50, 0.59, 0.50, 0.53)
    _draw_arrow(ax, 0.84, 0.59, 0.72, 0.53)

    # Branch A: Regression
    ax.add_patch(
        patches.FancyBboxPatch(
            (0.03, 0.05), 0.44, 0.31,
            boxstyle="round,pad=0.015,rounding_size=0.025",
            facecolor="#F4ECF7", edgecolor="#7D3C98", linewidth=1.8,
        )
    )
    ax.text(0.25, 0.325, "분기 A. 신용 점수 예측 (회귀: Ridge)", ha="center", fontsize=11, fontweight="bold", color="#4A235A")
    _draw_box(
        ax, 0.06, 0.18, 0.38, 0.11,
        "가중치 곱셈 계산",
        "375 + (-1.36x58) + (+2.12x-35) + (+1.10x-29)\n= 약 190점 (0~1000점 범위 clip)",
        "#FFFFFF", "#7D3C98", "#4A235A", 8.8,
    )
    _draw_box(
        ax, 0.06, 0.07, 0.38, 0.085,
        "최종 회귀 결론: 예상 신용 점수 190점",
        "하위 위험 구간 -> 우대 금리 불가 / 한도 대폭 축소",
        "#E8DAEF", "#7D3C98", "#4A235A", 9.0,
    )

    # Branch B: Classification
    ax.add_patch(
        patches.FancyBboxPatch(
            (0.53, 0.05), 0.44, 0.31,
            boxstyle="round,pad=0.015,rounding_size=0.025",
            facecolor="#EAFAF1", edgecolor="#1E8449", linewidth=1.8,
        )
    )
    ax.text(0.75, 0.325, "분기 B. 연체 위험 예측 (분류: RandomForest)", ha="center", fontsize=11, fontweight="bold", color="#145A32")
    _draw_box(
        ax, 0.56, 0.18, 0.38, 0.11,
        "100그루 결정나무 다수결 확률 산출",
        "100그루 중 78그루가 '연체(1)' 투표\n-> 예측 연체 확률 p = 0.78 (78%)",
        "#FFFFFF", "#1E8449", "#145A32", 8.8,
    )
    _draw_box(
        ax, 0.56, 0.07, 0.38, 0.085,
        "최종 분류 결론: 대출 자동 거절 (p >= 0.50)",
        "정책 기준: <0.16 승인 | 0.16~0.50 보류 | >=0.50 거절",
        "#FADBD8", "#C0392B", "#78281F", 9.0,
    )

    _draw_arrow(ax, 0.35, 0.42, 0.25, 0.36, "#7D3C98")
    _draw_arrow(ax, 0.65, 0.42, 0.75, 0.36, "#1E8449")

    save_path = out_dir / "07_customer_pipeline_walkthrough.png"
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


def main() -> None:
    """모든 아키텍처 및 개념 원리 다이어그램 PNG를 diagrams/ 폴더에 생성한다."""
    configure_korean_font()
    DEFAULT_DIAGRAM_DIR.mkdir(parents=True, exist_ok=True)
    generators = [
        generate_01_architecture,
        generate_02_data_leakage,
        generate_03_reg_vs_clf,
        generate_04_imbalance_and_regularization,
        generate_05_cm_roc_guide,
        generate_06_rf_gridsearch,
        generate_07_customer_walkthrough,
    ]
    for gen in generators:
        path = gen(DEFAULT_DIAGRAM_DIR)
        print(f"Generated diagram: {path}")


if __name__ == "__main__":
    main()
