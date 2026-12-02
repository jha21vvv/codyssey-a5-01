"""금융 ML 파이프라인 무결성, 데이터 누수 방지 및 엣지케이스 단위 테스트."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.baseline import RuleBasedCreditBaseline
from src.classification_models import (
    benchmark_and_select_model,
    train_and_evaluate_classification,
)
from src.config import ALPHA_GRID, RANDOM_STATE
from src.data_pipeline import (
    AgeGroupFeatureAdder,
    build_preprocessor,
    get_transformed_feature_names,
    load_finance_data,
    split_dataset,
)
from src.regression_models import (
    compute_alpha_coefficient_paths,
    train_and_evaluate_regression,
)
from src.visualization import (
    plot_alpha_coefficient_paths,
    plot_confusion_matrices,
    plot_feature_importance,
    plot_roc_auc_curves,
)


def _make_synthetic_df(n_samples: int = 200, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """초고속 단위 테스트용 가상 금융 데이터프레임을 생성한다."""
    rng = np.random.default_rng(seed)
    annual_income = np.maximum(rng.normal(5000, 2000, n_samples).round(0), 1500)
    debt_ratio = rng.uniform(0, 1, n_samples).round(2)
    overdue_count = rng.poisson(0.5, n_samples)

    credit_score = (
        300
        + (annual_income / 100.0) * 3.0
        - (overdue_count * 50.0)
        - (debt_ratio * 100.0)
        + rng.normal(0, 25, n_samples)
    )
    credit_score = np.clip(credit_score, 0, 1000).round(0)
    threshold = np.quantile(credit_score, 0.2)
    is_overdue = np.where((credit_score < threshold) & (rng.random(n_samples) > 0.15), 1, 0)

    return pd.DataFrame(
        {
            "age": rng.integers(20, 70, n_samples),
            "annual_income": annual_income,
            "spending_score": rng.integers(1, 100, n_samples),
            "debt_ratio": debt_ratio,
            "credit_card_count": rng.integers(1, 10, n_samples),
            "overdue_count_6m": overdue_count,
            "credit_score": credit_score,
            "is_overdue": is_overdue,
        }
    )


class TestDataPipeline(unittest.TestCase):
    """데이터 로드, 분할, 전처리 파이프라인 및 데이터 누수 방지 검증."""

    def test_load_finance_data_missing_file(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_finance_data("non_existent_finance_file_12345.csv")

    def test_load_finance_data_empty_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            empty_path = Path(tmpdir) / "empty.csv"
            pd.DataFrame(columns=["age", "annual_income"]).to_csv(empty_path, index=False)
            with self.assertRaises(ValueError):
                load_finance_data(empty_path)

    def test_load_finance_data_missing_columns(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_path = Path(tmpdir) / "bad.csv"
            pd.DataFrame({"age": [30], "annual_income": [4000]}).to_csv(bad_path, index=False)
            with self.assertRaises(ValueError):
                load_finance_data(bad_path)

    def test_split_dataset_ratio_and_determinism(self) -> None:
        df = _make_synthetic_df(200)
        split1 = split_dataset(df, test_size=0.2, random_state=RANDOM_STATE)
        split2 = split_dataset(df, test_size=0.2, random_state=RANDOM_STATE)

        self.assertEqual(len(split1.X_train), 160)
        self.assertEqual(len(split1.X_test), 40)
        pd.testing.assert_frame_equal(split1.X_train, split2.X_train)
        pd.testing.assert_series_equal(split1.y_clf_test, split2.y_clf_test)

    def test_split_dataset_invalid_test_size(self) -> None:
        df = _make_synthetic_df(50)
        with self.assertRaises(ValueError):
            split_dataset(df, test_size=1.5)

    def test_preprocessor_handles_missing_and_prevents_leakage(self) -> None:
        df = _make_synthetic_df(100)
        split = split_dataset(df)

        X_train = split.X_train.copy()
        X_test = split.X_test.copy()
        # 결측치 주입
        X_train.loc[0, "annual_income"] = np.nan
        X_train.loc[1, "age"] = np.nan
        # 테스트 셋에 극단치 주입 (누수 여부 검증)
        X_test_extreme = X_test.copy()
        X_test_extreme.loc[0, "annual_income"] = 99999999.0

        preprocessor = build_preprocessor()
        Xt_train = preprocessor.fit_transform(X_train)
        Xt_test = preprocessor.transform(X_test_extreme)

        self.assertFalse(np.isnan(Xt_train).any())
        self.assertFalse(np.isnan(Xt_test).any())

        # 스케일러의 평균은 오직 X_train 중앙값 대치 후 통계량만 반영해야 함
        col_tf = preprocessor.named_steps["column_transformer"]
        scaler = col_tf.named_transformers_["num"].named_steps["scaler"]
        income_mean_learned = scaler.mean_[1]
        self.assertLess(income_mean_learned, 20000.0)

        feature_names = get_transformed_feature_names(preprocessor)
        self.assertIn("annual_income", feature_names)
        self.assertTrue(any(name.startswith("age_group_") for name in feature_names))


class TestRuleBasedBaseline(unittest.TestCase):
    """6개 if-else 규칙 기반 베이스라인 동작 및 지표 검증."""

    def test_rules_trigger_correctly(self) -> None:
        baseline = RuleBasedCreditBaseline(decision_threshold=2)

        high_risk_customer = pd.Series(
            {
                "age": 24,
                "annual_income": 2000,
                "spending_score": 85,
                "debt_ratio": 0.85,
                "credit_card_count": 8,
                "overdue_count_6m": 3,
            }
        )
        points, rules = baseline.score_single_customer(high_risk_customer)
        self.assertGreaterEqual(len(rules), 5)
        self.assertGreaterEqual(points, 10)

        safe_customer = pd.Series(
            {
                "age": 42,
                "annual_income": 8500,
                "spending_score": 35,
                "debt_ratio": 0.15,
                "credit_card_count": 2,
                "overdue_count_6m": 0,
            }
        )
        safe_points, safe_rules = baseline.score_single_customer(safe_customer)
        self.assertEqual(safe_points, 0)
        self.assertEqual(safe_rules, [])

    def test_baseline_evaluate_metrics(self) -> None:
        df = _make_synthetic_df(150)
        split = split_dataset(df)
        baseline = RuleBasedCreditBaseline(decision_threshold=2)
        metrics = baseline.evaluate(split.X_test, split.y_clf_test)

        for key in ("accuracy", "precision", "recall", "f1_score", "roc_auc", "confusion_matrix"):
            self.assertIn(key, metrics)
        self.assertGreaterEqual(metrics["roc_auc"], 0.0)
        self.assertLessEqual(metrics["roc_auc"], 1.0)


class TestModelsAndVisualization(unittest.TestCase):
    """회귀(Ridge/Lasso), 분류(Balanced + GridSearchCV) 및 시각화 생성 검증."""

    def setUp(self) -> None:
        self.df = _make_synthetic_df(200)
        self.split = split_dataset(self.df)

    def test_regression_models_and_alpha_shrinkage(self) -> None:
        reg_res = train_and_evaluate_regression(
            self.split.X_train,
            self.split.y_reg_train,
            self.split.X_test,
            self.split.y_reg_test,
        )
        self.assertEqual(len(reg_res["metrics"]), 3)
        for row in reg_res["metrics"]:
            self.assertGreaterEqual(row["pred_min"], 0.0)
            self.assertLessEqual(row["pred_max"], 1000.0)
            self.assertGreater(row["test_r2"], 0.5)

        ridge_df = reg_res["ridge_alpha_paths"]
        lasso_df = reg_res["lasso_alpha_paths"]
        self.assertEqual(list(ridge_df.index), ALPHA_GRID)
        self.assertEqual(list(lasso_df.index), ALPHA_GRID)

        # 규제 강도(alpha)가 커질수록 계수 L1 노름은 감소해야 함
        self.assertLess(
            np.abs(lasso_df.loc[100.0]).sum(),
            np.abs(lasso_df.loc[0.01]).sum(),
        )

    def test_classification_models_and_feature_importance(self) -> None:
        fast_grid = {
            "model__n_estimators": [10],
            "model__max_depth": [4, None],
        }
        clf_res = train_and_evaluate_classification(
            self.split.X_train,
            self.split.y_clf_train,
            self.split.X_test,
            self.split.y_clf_test,
            param_grid=fast_grid,
            cv_folds=3,
        )
        self.assertEqual(len(clf_res["metrics"]), 3)
        self.assertEqual(clf_res["grid_total_combinations"], 2)

        imp_df = clf_res["feature_importance"]
        self.assertAlmostEqual(float(imp_df["importance"].sum()), 1.0, places=5)
        self.assertTrue(imp_df["importance"].is_monotonic_decreasing)

        # 평가 항목 #13: 앙상블 편향/분산 실증 결과 구조 검증
        bv = clf_res["bias_variance_study"]
        self.assertIn("single_tree", bv)
        self.assertIn("random_forest", bv)
        self.assertIn("cv_f1_std", bv["random_forest"])

        # 평가 항목 #16: 비용 기반 임계값 최적화 결과 검증
        cost_res = clf_res["cost_threshold_analysis"]
        self.assertLessEqual(
            cost_res["optimal_cost_threshold"]["total_cost"],
            cost_res["default_threshold_0_50"]["total_cost"],
        )
        self.assertAlmostEqual(cost_res["theoretical_bayes_threshold"], 50.0 / 550.0, places=4)

        # 평가 항목 #15: 서비스 우선순위(속도 vs 정확도) 기반 모델 선택 검증
        sel_speed = benchmark_and_select_model(
            fitted_models=clf_res["pipelines"],
            metrics_list=clf_res["metrics"],
            X_test=self.split.X_test,
            service_priority="speed",
        )
        sel_acc = benchmark_and_select_model(
            fitted_models=clf_res["pipelines"],
            metrics_list=clf_res["metrics"],
            X_test=self.split.X_test,
            service_priority="accuracy",
        )
        self.assertEqual(len(sel_speed["benchmarks"]), 3)
        self.assertIn(sel_speed["recommended_model"], clf_res["pipelines"])
        self.assertIn(sel_acc["recommended_model"], clf_res["pipelines"])

    def test_visualizations_save_png_files(self) -> None:
        ridge_df, lasso_df = compute_alpha_coefficient_paths(
            self.split.X_train, self.split.y_reg_train
        )
        baseline = RuleBasedCreditBaseline()
        base_m = baseline.evaluate(self.split.X_test, self.split.y_clf_test)

        fast_grid = {"model__n_estimators": [10], "model__max_depth": [4]}
        clf_res = train_and_evaluate_classification(
            self.split.X_train,
            self.split.y_clf_train,
            self.split.X_test,
            self.split.y_clf_test,
            param_grid=fast_grid,
            cv_folds=2,
        )
        all_clf = [base_m] + clf_res["metrics"]

        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            p1 = plot_alpha_coefficient_paths(ridge_df, lasso_df, out / "alpha.png")
            p2 = plot_confusion_matrices(all_clf, out / "cm.png")
            p3 = plot_roc_auc_curves(self.split.y_clf_test, all_clf, out / "roc.png")
            p4 = plot_feature_importance(clf_res["feature_importance"], out / "fi.png")

            for path in (p1, p2, p3, p4):
                self.assertTrue(path.exists())
                self.assertGreater(path.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
