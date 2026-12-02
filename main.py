"""금융 신용 점수 예측(회귀) 및 연체 위험 예측(분류) 전체 ML 파이프라인 실행 CLI."""

# [1차]: 명령행 인자(--data, --output-dir, --skip-plots) 파싱을 위해 argparse를 불러옵니다.
# [2차]: 터미널에서 옵션을 붙여 프로그램을 실행할 수 있게 해 주는 주문 접수원입니다.
import argparse
# [1차]: 최종 실행 지표를 metrics_summary.json으로 저장하기 위해 json 모듈을 불러옵니다.
# [2차]: 성적표 숫자를 다른 프로그램도 쉽게 읽을 수 있는 표준 문서(JSON)로 저장하는 도구입니다.
import json
# [1차]: Windows 콘솔 표준 출력 UTF-8 재설정을 위해 sys 모듈을 불러옵니다.
# [2차]: 터미널 창에 한글이 깨지지 않게 출력 통로를 조절하는 시스템 도구입니다.
import sys
# [1차]: 파일 및 출력 디렉터리 경로 처리를 위해 pathlib.Path를 불러옵니다.
# [2차]: 폴더와 파일 주소를 깔끔하게 다루는 주소록 도구입니다.
from pathlib import Path
# [1차]: 타입 힌트(Dict, List)를 명시하기 위해 typing 모듈을 불러옵니다.
# [2차]: 함수의 입출력 자료 형태를 안내하는 이름표 도구입니다.
from typing import Dict, List

# [1차]: 프로젝트의 각 책임 모듈(베이스라인, 분류, 설정, 전처리, 회귀, 시각화)을 불러옵니다.
# [2차]: 각 부서 전문가(심사규칙·전처리·회귀·분류·디자이너)를 총지휘 본부로 소집합니다.
from src.baseline import RuleBasedCreditBaseline
from src.classification_models import (
    benchmark_and_select_model,
    train_and_evaluate_classification,
)
from src.config import DEFAULT_DATA_PATH, DEFAULT_OUTPUT_DIR, RANDOM_STATE, TEST_SIZE
from src.data_pipeline import load_finance_data, split_dataset
from src.regression_models import train_and_evaluate_regression
from src.visualization import (
    plot_alpha_coefficient_paths,
    plot_confusion_matrices,
    plot_cost_threshold_curve,
    plot_feature_importance,
    plot_roc_auc_curves,
)


# [1차]: stdout이 reconfigure 메서드를 지원하면 인코딩을 UTF-8로 강제 전환합니다.
# [2차]: 윈도우 터미널에서도 한글 성적표가 외계어로 깨지지 않게 출력 언어를 UTF-8로 맞춥니다.
def _configure_utf8_stdout() -> None:
    """Windows 콘솔 환경에서 한글 출력 깨짐을 방지하기 위해 UTF-8을 강제한다."""
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass


# [1차]: JSON 직렬화가 불가능한 numpy 배열(y_pred, y_prob)을 제외한 순수 지표 딕셔너리 목록을 생성합니다.
# [2차]: 요약 보고서에 필요 없는 거대한 예측 배열은 빼고 핵심 점수 숫자만 깔끔하게 추려 냅니다.
def _serialize_classification_metrics(items: List[Dict[str, object]]) -> List[Dict[str, object]]:
    """JSON 저장을 위해 numpy 배열(y_pred, y_prob)을 제외한 지표 딕셔너리 목록을 반환한다."""
    cleaned: List[Dict[str, object]] = []
    for item in items:
        row = {k: v for k, v in item.items() if k not in {"y_pred", "y_prob"}}
        cleaned.append(row)
    return cleaned


# [1차]: 데이터 로드 -> 8:2 분할 -> 베이스라인 -> 회귀 -> 분류 -> 차트 4종 -> 요약 JSON 저장을 일괄 수행합니다.
# [2차]: 총지휘자가 1번 공정부터 마지막 보고서 인쇄까지 전체 공장을 한 번에 가동하는 메인 엔진입니다.
def run_full_pipeline(
    data_path: Path = DEFAULT_DATA_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    skip_plots: bool = False,
    service_priority: str = "balanced",
) -> Dict[str, object]:
    """데이터 로드부터 베이스라인/회귀/분류 모델 학습, 시각화, 요약 JSON 저장까지 일괄 수행한다."""
    # [1차]: CSV를 검증 로드한 뒤 시드 42 고정 8:2 계층 분할로 Train/Test를 격리합니다.
    # [2차]: 고객 명단을 검문해 불러온 뒤 공부용(8천)과 시험용(2천)으로 먼저 딱 갈라놓습니다.
    df = load_finance_data(data_path)
    dataset = split_dataset(df, test_size=TEST_SIZE, random_state=RANDOM_STATE)

    # 1. 규칙 기반 베이스라인 평가
    # [1차]: 6개 if-else 규칙 베이스라인 모델로 Test Set 기준 성능을 측정합니다.
    # [2차]: 먼저 베테랑 은행원의 수기 체크리스트가 시험지에서 몇 점을 받는지 기록합니다.
    baseline = RuleBasedCreditBaseline(decision_threshold=2)
    baseline_metrics = baseline.evaluate(dataset.X_test, dataset.y_clf_test)

    # 2. 신용 점수 예측 (회귀) 학습 및 평가
    # [1차]: Linear/Ridge/Lasso 5-Fold CV, Test 평가 및 Alpha별 계수 변화 경로를 산출합니다.
    # [2차]: 회귀 팀을 가동해 0~1000점 신용 점수 예측 성적표와 Alpha 계수 표를 뽑습니다.
    reg_results = train_and_evaluate_regression(
        dataset.X_train,
        dataset.y_reg_train,
        dataset.X_test,
        dataset.y_reg_test,
    )

    # 3. 연체 위험 예측 (분류) 학습 및 평가
    # [1차]: 기본 LR, 균형 LR, GridSearchCV 최적화 균형 RF를 학습·평가하고 특징 중요도를 추출합니다.
    # [2차]: 분류 팀을 가동해 불균형 처리 효과와 36조합 최적화 앙상블 우승 모델을 평가합니다.
    clf_results = train_and_evaluate_classification(
        dataset.X_train,
        dataset.y_clf_train,
        dataset.X_test,
        dataset.y_clf_test,
    )

    # [1차]: 베이스라인 성적과 ML 분류 모델 3종 성적을 단일 비교 리스트로 결합합니다.
    # [2차]: 사람 규칙과 AI 모델 3명의 성적표를 한 줄로 나란히 세워 비교 준비를 마칩니다.
    all_clf_comparison = [baseline_metrics] + clf_results["metrics"]

    # [1차]: 운영 제약(추론 대기시간·모델 리소스)을 실측하고 서비스 우선순위(정확도 vs 속도)에 따른 권장 모델을 결정합니다.
    # [2차]: 모든 모델의 속도와 용량을 측정한 뒤 현재 서비스 목표(속도/정확도/균형)에 맞는 운영 모델을 자동 선정합니다.
    all_clf_models = {"Rule-Based Baseline (6 Rules)": baseline}
    all_clf_models.update(clf_results["pipelines"])
    service_model_selection = benchmark_and_select_model(
        fitted_models=all_clf_models,
        metrics_list=all_clf_comparison,
        X_test=dataset.X_test,
        service_priority=service_priority,
        max_latency_ms_per_req=10.0,
    )

    # [1차]: 결과 저장 폴더를 생성하고 skip_plots가 False이면 필수 4종 PNG 차트를 저장합니다.
    # [2차]: 결과물 보관함을 만들고 디자이너에게 4장의 핵심 그래프를 그려 달라고 지시합니다.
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
            plot_cost_threshold_curve(
                clf_results["cost_threshold_analysis"],
                output_dir / "threshold_cost_curve.png",
            ),
        ]
        generated_plots = [str(p) for p in plot_files]

    # [1차]: JSON 용량 최적화를 위해 비용 임계값 분석에서 전체 91개 스윕 배열을 제외한 요약본을 추출합니다.
    # [2차]: 요약 보고서 JSON에는 핵심 비교 결과만 깔끔히 담고 긴 시뮬레이션 표는 생략합니다.
    cost_summary = {
        k: v for k, v in clf_results["cost_threshold_analysis"].items() if k != "sweep"
    }

    # [1차]: 데이터셋 통계·회귀 지표·분류 비교표·최적 RF 정보·상위 6개 특징 중요도·분산 실증·비용 임계값을 JSON으로 조립합니다.
    # [2차]: 전체 실험의 핵심 숫자를 한 장의 종합 요약 보고서(JSON)로 포장합니다.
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
        "ensemble_bias_variance_study": clf_results["bias_variance_study"],
        "cost_based_threshold_analysis": cost_summary,
        "service_model_selection": service_model_selection,
        "generated_plots": generated_plots,
    }

    # [1차]: 요약 딕셔너리를 UTF-8 한글 보존(ensure_ascii=False) JSON 파일로 디스크에 기록합니다.
    # [2차]: 완성된 요약 보고서를 outputs/metrics_summary.json 파일로 저장합니다.
    summary_path = output_dir / "metrics_summary.json"
    summary_path.write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary_payload


# [1차]: summary 딕셔너리를 읽어 회귀·분류·GridSearchCV·특징 중요도 표를 터미널에 정렬 출력합니다.
# [2차]: 방금 뽑아낸 실험 성적표를 사람이 읽기 좋게 깔끔한 터미널 표로 인쇄해 보여 줍니다.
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


# [1차]: argparse.ArgumentParser로 CLI 옵션 3개를 정의하고 파싱된 Namespace를 반환합니다.
# [2차]: 사용자가 터미널에 입력한 옵션(--data 등)을 읽어 들이는 주문서 해독기입니다.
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
    parser.add_argument(
        "--service-priority",
        choices=["speed", "accuracy", "balanced"],
        default="balanced",
        help="운영 서비스 우선순위 정책 선택 (speed: 초저지연, accuracy: 정확도 최우선, balanced: SLA 균형)",
    )
    return parser.parse_args()


# [1차]: UTF-8 콘솔 설정 -> CLI 인자 파싱 -> 전체 파이프라인 실행 -> 콘솔 리포트 출력을 순차 호출합니다.
# [2차]: 프로그램 시작 버튼을 누르면 준비부터 실행, 성적표 출력까지 차례대로 진행하는 출발점입니다.
def main() -> None:
    """CLI 엔트리포인트."""
    _configure_utf8_stdout()
    args = parse_args()
    summary = run_full_pipeline(
        data_path=args.data,
        output_dir=args.output_dir,
        skip_plots=args.skip_plots,
        service_priority=args.service_priority,
    )
    _print_console_report(summary)


# [1차]: 스크립트가 직접 실행될 때만 main()을 호출하도록 파이썬 진입점 가드를 설정합니다.
# [2차]: 다른 파일이 이 파일을 부품으로 빌려 갈 때는 자동 실행되지 않게 막아 주는 안전 스위치입니다.
if __name__ == "__main__":
    main()
