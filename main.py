"""금융 신용 점수 예측(회귀) 및 연체 위험 예측(분류) 전체 ML 파이프라인 실행 CLI."""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

from src.baseline import RuleBasedCreditBaseline
from src.classification_models import train_and_evaluate_classification
from src.config import DEFAULT_DATA_PATH, DEFAULT_OUTPUT_DIR, RANDOM_STATE, TEST_SIZE
from src.data_pipeline import load_finance_data, split_dataset
from src.regression_models import train_and_evaluate_regression
from src.visualization import (
    plot_alpha_coefficient_paths,
    plot_confusion_matrices,
    plot_feature_importance,
    plot_roc_auc_curves,
)


def _configure_utf8_stdout() -> None:
    """Windows 콘솔 환경에서 한글 출력 깨짐을 방지하기 위해 UTF-8을 강제한다."""
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass


def _serialize_classification_metrics(items: List[Dict[str, object]]) -> List[Dict[str, object]]:
    """JSON 저장을 위해 numpy 배열(y_pred, y_prob)을 제외한 지표 딕셔너리 목록을 반환한다."""
    cleaned: List[Dict[str, object]] = []
    for item in items:
        row = {k: v for k, v in item.items() if k not in {"y_pred", "y_prob"}}
        cleaned.append(row)
    return cleaned


def run_full_pipeline(
    data_path: Path = DEFAULT_DATA_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    skip_plots: bool = False,
) -> Dict[str, object]:
    """데이터 로드부터 베이스라인/회귀/분류 모델 학습, 시각화, 요약 JSON 저장까지 일괄 수행한다."""
    df = load_finance_data(data_path)
    dataset = split_dataset(df, test_size=TEST_SIZE, random_state=RANDOM_STATE)

    # 1. 규칙 기반 베이스라인 평가
    baseline = RuleBasedCreditBaseline(decision_threshold=2)
    baseline_metrics = baseline.evaluate(dataset.X_test, dataset.y_clf_test)

    # 2. 신용 점수 예측 (회귀) 학습 및 평가
    reg_results = train_and_evaluate_regression(
        dataset.X_train,
        dataset.y_reg_train,
        dataset.X_test,
        dataset.y_reg_test,
    )

    # 3. 연체 위험 예측 (분류) 학습 및 평가
    clf_results = train_and_evaluate_classification(
        dataset.X_train,
        dataset.y_clf_train,
        dataset.X_test,
        dataset.y_clf_test,
    )

    all_clf_comparison = [baseline_metrics] + clf_results["metrics"]

    output_dir.mkdir(parents=True, exist_ok=True)
    generated_plots: List[str] = []

    if not skip_plots:
        plot_files = [
            plot_alpha_coefficient_paths(
                reg_results["ridge_alpha_paths"],
                reg_results["lasso_alpha_paths"],
                output_dir / "regression_alpha_coefficients.png",
            ),
            plot_confusion_matrices(
                all_clf_comparison,
                output_dir / "classification_confusion_matrix.png",
            ),
            plot_roc_auc_curves(
                dataset.y_clf_test,
                all_clf_comparison,
                output_dir / "classification_roc_auc.png",
            ),
            plot_feature_importance(
                clf_results["feature_importance"],
                output_dir / "feature_importance.png",
            ),
        ]
        generated_plots = [str(p) for p in plot_files]

    summary_payload: Dict[str, object] = {
        "dataset": {
            "total_samples": int(len(df)),
            "train_samples": int(len(dataset.X_train)),
            "test_samples": int(len(dataset.X_test)),
            "overdue_rate_pct": round(float(df["is_overdue"].mean() * 100.0), 2),
            "random_state": RANDOM_STATE,
        },
        "regression_metrics": reg_results["metrics"],
        "classification_comparison": _serialize_classification_metrics(all_clf_comparison),
        "best_rf_params": clf_results["best_rf_params"],
        "best_rf_cv_f1": clf_results["best_rf_cv_f1"],
        "grid_total_combinations": clf_results["grid_total_combinations"],
        "top_feature_importance": clf_results["feature_importance"].head(6).to_dict(orient="records"),
        "generated_plots": generated_plots,
    }

    summary_path = output_dir / "metrics_summary.json"
    summary_path.write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary_payload


def _print_console_report(summary: Dict[str, object]) -> None:
    """파이프라인 실행 결과를 콘솔에 표 형식으로 깔끔하게 출력한다."""
    ds = summary["dataset"]
    print("=" * 78)
    print("  [금융 신용 점수(회귀) & 연체 위험(분류) ML 파이프라인 실행 결과]")
    print("=" * 78)
    print(
        f"데이터셋: 총 {ds['total_samples']:,}건 "
        f"(Train {ds['train_samples']:,} / Test {ds['test_samples']:,}) | "
        f"연체율: {ds['overdue_rate_pct']:.2f}% | random_state={ds['random_state']}"
    )

    print("\n[1] 신용 점수 예측 (회귀) 성능 비교 (0~1000점 범위)")
    print("-" * 78)
    print(f"{'모델명':<26} | {'CV RMSE':>8} | {'Test RMSE':>9} | {'Test MAE':>8} | {'Test R2':>7}")
    print("-" * 78)
    for row in summary["regression_metrics"]:
        print(
            f"{row['model_name']:<26} | {row['cv_rmse']:>8.3f} | "
            f"{row['test_rmse']:>9.3f} | {row['test_mae']:>8.3f} | {row['test_r2']:>7.4f}"
        )

    print("\n[2] 베이스라인 vs 머신러닝 연체 예측 (분류) 성능 비교")
    print("-" * 78)
    print(f"{'모델명':<38} | {'Acc':>6} | {'Prec':>6} | {'Rec':>6} | {'F1':>6} | {'AUC':>6}")
    print("-" * 78)
    for row in summary["classification_comparison"]:
        print(
            f"{row['model_name']:<38} | {row['accuracy']:>6.4f} | "
            f"{row['precision']:>6.4f} | {row['recall']:>6.4f} | "
            f"{row['f1_score']:>6.4f} | {row['roc_auc']:>6.4f}"
        )

    print("\n[3] RandomForest GridSearchCV 최적화 결과")
    print("-" * 78)
    print(f"탐색 조합 수: {summary['grid_total_combinations']}개 (100개 이하 준수)")
    print(f"최적 하이퍼파라미터: {summary['best_rf_params']}")
    print(f"최적 5-Fold CV F1-Score: {summary['best_rf_cv_f1']:.4f}")

    print("\n[4] 특징 중요도 (Top 6)")
    print("-" * 78)
    for idx, feat in enumerate(summary["top_feature_importance"], start=1):
        print(f"  {idx}. {feat['feature']:<20}: {feat['importance']:.4f}")
    print("=" * 78)


def parse_args() -> argparse.Namespace:
    """CLI 명령행 인자를 파싱한다."""
    parser = argparse.ArgumentParser(
        description="금융 신용 점수 예측(회귀) 및 연체 위험 예측(분류) ML 파이프라인"
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="입력 CSV 데이터 파일 경로 (기본값: finance_data.csv)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="결과 차트 및 metrics_summary.json 저장 폴더 (기본값: outputs)",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="차트 이미지 생성을 생략하고 지표 계산만 수행",
    )
    return parser.parse_args()


def main() -> None:
    """CLI 엔트리포인트."""
    _configure_utf8_stdout()
    args = parse_args()
    summary = run_full_pipeline(
        data_path=args.data,
        output_dir=args.output_dir,
        skip_plots=args.skip_plots,
    )
    _print_console_report(summary)


if __name__ == "__main__":
    main()
