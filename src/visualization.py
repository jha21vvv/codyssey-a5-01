"""회귀 규제 계수 경로, 혼동 행렬, ROC-AUC 곡선, 특징 중요도 시각화 저장 모듈."""

from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import roc_curve

from src.config import configure_korean_font


def plot_alpha_coefficient_paths(
    ridge_df: pd.DataFrame,
    lasso_df: pd.DataFrame,
    save_path: Path,
) -> Path:
    """Ridge(L2)와 Lasso(L1)의 Alpha 변화에 따른 회귀 계수 변화 그래프를 저장한다."""
    configure_korean_font()
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=150)

    for col in ridge_df.columns:
        axes[0].plot(
            ridge_df.index,
            ridge_df[col],
            marker="o",
            linewidth=2.0,
            label=col,
        )
    axes[0].set_xscale("log")
    axes[0].set_xticks(ridge_df.index)
    axes[0].set_xticklabels([str(a) for a in ridge_df.index])
    axes[0].axhline(0.0, color="#666666", linestyle="--", linewidth=1.0)
    axes[0].set_title("Ridge (L2 규제) Alpha별 회귀 계수 변화", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("규제 강도 Alpha (로그 스케일)", fontsize=10)
    axes[0].set_ylabel("표준화 회귀 계수 (Weight)", fontsize=10)
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend(fontsize=8.5, loc="best")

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

    plt.suptitle("신용 점수 회귀 모델: 규제 강도(Alpha)에 따른 피처 가중치 수축 비교", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_confusion_matrices(
    comparison_results: List[Dict[str, object]],
    save_path: Path,
) -> Path:
    """베이스라인과 주요 머신러닝 분류 모델의 Confusion Matrix 히트맵을 나란히 저장한다."""
    configure_korean_font()
    save_path.parent.mkdir(parents=True, exist_ok=True)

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

    fig, axes = plt.subplots(1, len(selected), figsize=(5.2 * len(selected), 4.6), dpi=150)
    if len(selected) == 1:
        axes = [axes]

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


def plot_roc_auc_curves(
    y_test: pd.Series,
    comparison_results: List[Dict[str, object]],
    save_path: Path,
) -> Path:
    """베이스라인과 모든 분류 모델의 ROC 곡선 및 AUC 수치를 단일 그래프에 저장한다."""
    configure_korean_font()
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.2, 6.2), dpi=150)
    palette = ["#E63946", "#457B9D", "#2A9D8F", "#1D3557"]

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


def plot_feature_importance(
    importance_df: pd.DataFrame,
    save_path: Path,
    top_n: int = 10,
) -> Path:
    """최적 Random Forest 모델의 특징 중요도(Feature Importance) 가로 막대 차트를 저장한다."""
    configure_korean_font()
    save_path.parent.mkdir(parents=True, exist_ok=True)

    plot_df = importance_df.head(top_n).iloc[::-1]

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

    ax.set_xlim(0, max(plot_df["importance"]) * 1.18)
    ax.set_xlabel("특징 중요도 (Gini Importance)", fontsize=10.5)
    ax.set_ylabel("피처명 (Feature)", fontsize=10.5)
    ax.set_title("Random Forest 앙상블 모델 특징 중요도 (Feature Importance)", fontsize=13, fontweight="bold")
    ax.grid(axis="x", linestyle=":", alpha=0.6)

    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path
