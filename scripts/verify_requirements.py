"""평가자용 원클릭 과제 요구사항 자동 검증 러너 (터미널 표 / JSON 출력 지원)."""

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.baseline import RuleBasedCreditBaseline
from src.config import ALPHA_GRID, DEFAULT_DATA_PATH, DEFAULT_OUTPUT_DIR, RF_PARAM_GRID
from src.data_pipeline import build_preprocessor, load_finance_data, split_dataset


def _configure_utf8() -> None:
    """Windows 터미널 한글 출력을 안전하게 UTF-8로 설정한다."""
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass


def _check_markdown_relative_images() -> Dict[str, object]:
    """주요 마크다운 문서에 절대경로(file:///) 이미지가 없고 모든 상대경로 파일이 실존하는지 검사한다."""
    md_files = [
        PROJECT_ROOT / "README.md",
        PROJECT_ROOT / "스터디.md",
        PROJECT_ROOT / "REPORT.md",
        PROJECT_ROOT / "study" / "핵심_코드_스터디.md",
        PROJECT_ROOT / "study" / "3개월차_주니어_완전정복_가이드.md",
    ]
    violations: List[str] = []
    missing_targets: List[str] = []
    checked = 0
    total_images = 0
    pattern = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")

    for md_path in md_files:
        if not md_path.exists():
            continue
        checked += 1
        text = md_path.read_text(encoding="utf-8")
        for match in pattern.findall(text):
            total_images += 1
            if match.startswith("file:///") or re.match(r"^[A-Za-z]:\\", match):
                violations.append(f"{md_path.name}: {match}")
            else:
                resolved = (md_path.parent / match).resolve()
                if not resolved.exists():
                    missing_targets.append(f"{md_path.name} -> {match}")

    return {
        "name": "9. Markdown 상대경로 & 이미지 실존 검증",
        "passed": len(violations) == 0 and len(missing_targets) == 0 and checked > 0,
        "detail": f"문서 {checked}건, 이미지 {total_images}건 검사 (절대경로 {len(violations)}건, 깨진 링크 {len(missing_targets)}건)",
    }


def run_all_checks() -> Dict[str, object]:
    """과제 요구사항 9개 항목을 순차 검증하고 구조화된 결과 딕셔너리를 반환한다."""
    started = time.perf_counter()
    checks: List[Dict[str, object]] = []

    # 1. 데이터 파일 생성 및 불균형 확인
    df = load_finance_data(DEFAULT_DATA_PATH)
    overdue_rate = float(df["is_overdue"].mean() * 100.0)
    checks.append(
        {
            "name": "1. 데이터 생성 (10,000건 & 불균형)",
            "passed": len(df) == 10000 and 8.0 <= overdue_rate <= 20.0,
            "detail": f"샘플 {len(df):,}건, 연체율 {overdue_rate:.2f}%",
        }
    )

    # 2. .gitignore *.csv 제외 규칙
    gitignore_text = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    checks.append(
        {
            "name": "2. Git .gitignore (*.csv 제외)",
            "passed": "*.csv" in gitignore_text,
            "detail": ".gitignore 내 '*.csv' 패턴 등록 확인",
        }
    )

    # 3. 8:2 Stratified Split & 누수 방지 전처리
    split = split_dataset(df)
    prep = build_preprocessor()
    Xt_train = prep.fit_transform(split.X_train)
    X_test_extreme = split.X_test.copy()
    X_test_extreme.loc[0, "annual_income"] = 1e9
    Xt_test = prep.transform(X_test_extreme)
    scaler_mean = float(
        prep.named_steps["column_transformer"]
        .named_transformers_["num"]
        .named_steps["scaler"]
        .mean_[1]
    )
    checks.append(
        {
            "name": "3. 8:2 분할 & 데이터 누수 방지 Pipeline",
            "passed": (
                len(split.X_train) == 8000
                and len(split.X_test) == 2000
                and not np.isnan(Xt_train).any()
                and not np.isnan(Xt_test).any()
                and scaler_mean < 10000.0
            ),
            "detail": f"Train 8,000 / Test 2,000, Test 극단치 주입 후에도 scaler_mean={scaler_mean:.1f} 오염 없음",
        }
    )

    # 4. 규칙 기반 베이스라인 (5개 이상 규칙)
    baseline = RuleBasedCreditBaseline(decision_threshold=2)
    sample_high_risk = pd.Series(
        {
            "age": 24,
            "annual_income": 2000,
            "spending_score": 85,
            "debt_ratio": 0.85,
            "credit_card_count": 8,
            "overdue_count_6m": 3,
        }
    )
    _, triggered = baseline.score_single_customer(sample_high_risk)
    base_metrics = baseline.evaluate(split.X_test, split.y_clf_test)
    checks.append(
        {
            "name": "4. 규칙 기반 베이스라인 (6개 if-else)",
            "passed": len(triggered) >= 5 and 0.0 < base_metrics["f1_score"] < 1.0,
            "detail": f"트리거 규칙 {len(triggered)}개, F1={base_metrics['f1_score']:.4f}, AUC={base_metrics['roc_auc']:.4f}",
        }
    )

    # 5. metrics_summary.json 결과 확인 (회귀 + 분류 + GridSearchCV)
    summary_path = DEFAULT_OUTPUT_DIR / "metrics_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    reg_models = {m["model_name"]: m for m in summary["regression_metrics"]}
    clf_models = {m["model_name"]: m for m in summary["classification_comparison"]}
    rf_m = clf_models["RandomForest (GridSearchCV + Balanced)"]
    base_m = clf_models["Rule-Based Baseline (6 Rules)"]
    total_grid = 1
    for v in RF_PARAM_GRID.values():
        total_grid *= len(v)

    checks.append(
        {
            "name": "5. 회귀 모델 (Ridge/Lasso & RMSE/MAE/R²)",
            "passed": (
                "Ridge (alpha=1.0)" in reg_models
                and "Lasso (alpha=1.0)" in reg_models
                and ALPHA_GRID == [0.01, 0.1, 1.0, 10.0, 100.0]
                and reg_models["Ridge (alpha=1.0)"]["test_r2"] > 0.80
            ),
            "detail": f"Ridge Test RMSE={reg_models['Ridge (alpha=1.0)']['test_rmse']:.3f}, R²={reg_models['Ridge (alpha=1.0)']['test_r2']:.4f}",
        }
    )

    checks.append(
        {
            "name": "6. 분류 불균형 처리 & 앙상블 GridSearchCV",
            "passed": (
                total_grid <= 100
                and rf_m["f1_score"] > base_m["f1_score"]
                and rf_m["roc_auc"] > base_m["roc_auc"]
            ),
            "detail": f"GridSearch {total_grid}조합(<=100), RF F1={rf_m['f1_score']:.4f} vs Baseline {base_m['f1_score']:.4f}, AUC={rf_m['roc_auc']:.4f}",
        }
    )

    # 7. 필수 시각화 산출물 확인
    required_plots = [
        DEFAULT_OUTPUT_DIR / "regression_alpha_coefficients.png",
        DEFAULT_OUTPUT_DIR / "classification_confusion_matrix.png",
        DEFAULT_OUTPUT_DIR / "classification_roc_auc.png",
        DEFAULT_OUTPUT_DIR / "feature_importance.png",
    ]
    missing_plots = [p.name for p in required_plots if not p.exists()]
    checks.append(
        {
            "name": "7. 필수 시각화 차트 4종 생성",
            "passed": len(missing_plots) == 0,
            "detail": f"4종 PNG 존재 확인 (누락 {len(missing_plots)}건)",
        }
    )

    # 8. 단위 테스트 자동화 100% 통과 확인
    test_proc = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
    )
    checks.append(
        {
            "name": "8. 단위 테스트 스위트 (unittest)",
            "passed": test_proc.returncode == 0,
            "detail": "전체 단위 테스트 100% PASS" if test_proc.returncode == 0 else test_proc.stderr.strip(),
        }
    )

    # 9. 마크다운 이미지 상대경로 규칙
    checks.append(_check_markdown_relative_images())

    elapsed = round(time.perf_counter() - started, 3)
    passed_count = sum(1 for c in checks if c["passed"])
    return {
        "total_checks": len(checks),
        "passed_checks": passed_count,
        "pass_rate_pct": round(passed_count / len(checks) * 100.0, 1),
        "elapsed_seconds": elapsed,
        "all_passed": passed_count == len(checks),
        "checks": checks,
    }


def main() -> None:
    """평가자 검증 러너 CLI 엔트리포인트."""
    _configure_utf8()
    parser = argparse.ArgumentParser(description="과제 요구사항 원클릭 자동 검증 러너")
    parser.add_argument("--json", action="store_true", help="검증 결과를 JSON 포맷으로 출력")
    args = parser.parse_args()

    report = run_all_checks()

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print("=" * 84)
        print("  [평가자용 원클릭 요구사항 자동 검증 리포트 (verify_requirements.py)]")
        print("=" * 84)
        for item in report["checks"]:
            badge = "[PASS]" if item["passed"] else "[FAIL]"
            print(f" {badge} {item['name']:<40} | {item['detail']}")
        print("-" * 84)
        print(
            f" 총 {report['total_checks']}개 항목 중 {report['passed_checks']}개 통과 "
            f"({report['pass_rate_pct']:.1f}%) | 소요 시간: {report['elapsed_seconds']}s"
        )
        print("=" * 84)

    sys.exit(0 if report["all_passed"] else 1)


if __name__ == "__main__":
    main()
