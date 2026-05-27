"""
Evaluation metrics and diagnostic visualizations for velocity estimation.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import logging

logger = logging.getLogger(__name__)


class VelocityEvaluator:
    """Evaluates velocity estimation performance and builds diagnostic validation plots."""

    def __init__(self, output_dir: str = "results"):
        """
        Args:
            output_dir: Base directory where charts and markdown logs will be saved.
        """
        self.output_dir = Path(output_dir)
        self.viz_dir = self.output_dir / "visualizations"
        self.viz_dir.mkdir(parents=True, exist_ok=True)

    def calculate_metrics(
        self, y_true: np.ndarray, y_pred: np.ndarray
    ) -> Dict[str, float]:
        """Calculate comprehensive error metrics (MAE, RMSE, MAPE, R2)."""
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)

        valid_mask = np.isfinite(y_true) & np.isfinite(y_pred)
        y_true = y_true[valid_mask]
        y_pred = y_pred[valid_mask]

        if len(y_true) == 0:
            return {
                "mae": np.nan,
                "rmse": np.nan,
                "mape": np.nan,
                "r2": np.nan,
                "max_error": np.nan,
                "median_error": np.nan,
                "n_samples": 0,
            }

        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))

        mape_mask = y_true != 0
        if np.sum(mape_mask) > 0:
            mape = (
                np.mean(
                    np.abs((y_true[mape_mask] - y_pred[mape_mask]) / y_true[mape_mask])
                )
                * 100
            )
        else:
            mape = np.nan

        # Guard R2 calculation against single-element evaluation arrays
        r2 = r2_score(y_true, y_pred) if len(y_true) > 1 else 0.0

        return {
            "mae": float(mae),
            "rmse": float(rmse),
            "mape": float(mape),
            "r2": float(r2),
            "max_error": float(np.max(np.abs(y_true - y_pred))),
            "median_error": float(np.median(np.abs(y_true - y_pred))),
            "n_samples": int(len(y_true)),
        }

    def create_error_distribution(
        self, y_true: np.ndarray, y_pred: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """Analyze residual error distribution properties."""
        errors = y_pred - y_true
        abs_errors = np.abs(errors)

        return {
            "errors": errors,
            "abs_errors": abs_errors,
            "error_mean": np.mean(errors),
            "error_std": np.std(errors),
            "error_percentiles": np.percentile(abs_errors, [25, 50, 75, 90, 95, 99]),
        }

    def evaluate_video_results(self, results: List[Dict], ground_truth: float) -> Dict:
        """
        Evaluate aggregated tracking results from a single video run.
        Aligned with Day 3-4 '_ms' velocity naming conventions.
        """
        # CRITICAL FIX: Pull 'mean_velocity_ms' instead of uncalibrated 'mean_velocity'
        velocities = np.array(
            [r["mean_velocity_ms"] for r in results if "mean_velocity_ms" in r]
        )

        if velocities.size == 0:
            return {
                "video_mean_velocity": 0.0,
                "video_median_velocity": 0.0,
                "video_std_velocity": 0.0,
                "ground_truth": ground_truth,
                "absolute_error": np.nan,
                "relative_error_percent": np.nan,
                "num_frames": 0,
            }

        video_mean = np.mean(velocities)
        video_median = np.median(velocities)
        video_std = np.std(velocities)

        error = video_mean - ground_truth
        relative_error = (error / ground_truth) * 100 if ground_truth != 0 else np.nan

        return {
            "video_mean_velocity": float(video_mean),
            "video_median_velocity": float(video_median),
            "video_std_velocity": float(video_std),
            "ground_truth": float(ground_truth),
            "absolute_error": float(abs(error)),
            "relative_error_percent": float(relative_error),
            "num_frames": len(results),
        }

    def generate_validation_plot(self, df_results: pd.DataFrame):
        """Generates a professional scatter plot comparing True vs. Predicted velocities."""
        plt.figure(figsize=(9, 7))
        sns.set_theme(style="whitegrid")

        # Scatter layout grouped visually by river site groupings
        sns.scatterplot(
            data=df_results,
            x="y_true",
            y="y_pred",
            hue="site_tag",
            style="site_tag",
            s=130,
            alpha=0.9,
            edgecolor="w",
            linewidth=1.2,
        )

        # Generate 1:1 line mapping bounds
        all_vals = np.concatenate(
            [df_results["y_true"].values, df_results["y_pred"].values]
        )
        min_val, max_val = all_vals.min() * 0.8, all_vals.max() * 1.2
        plt.plot(
            [min_val, max_val],
            [min_val, max_val],
            color="red",
            linestyle="--",
            alpha=0.7,
            label="Ideal 1:1 Fit",
        )

        metrics = self.calculate_metrics(
            df_results["y_true"].values, df_results["y_pred"].values
        )
        text_str = (
            f"Overall Performance:\n"
            f"R²: {metrics['r2']:.3f}\n"
            f"RMSE: {metrics['rmse']:.3f} m/s\n"
            f"MAE: {metrics['mae']:.3f} m/s\n"
            f"MAPE: {metrics['mape']:.1f}%"
        )

        props = dict(boxstyle="round", facecolor="wheat", alpha=0.5)
        plt.gca().text(
            0.05,
            0.95,
            text_str,
            transform=plt.gca().transAxes,
            fontsize=11,
            verticalalignment="top",
            bbox=props,
        )

        plt.title(
            "River Surface Velocity Verification: Model vs Ground Truth",
            fontsize=13,
            pad=15,
        )
        plt.xlabel("Ground Truth Velocity (m/s)", fontsize=11)
        plt.ylabel("Estimated Model Velocity (m/s)", fontsize=11)
        plt.xlim(min_val, max_val)
        plt.ylim(min_val, max_val)
        plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")

        plt.tight_layout()
        save_path = self.viz_dir / "model_validation_accuracy.png"
        plt.savefig(save_path, dpi=150)
        plt.close()
        logger.info(f"Diagnostic validation chart saved successfully to {save_path}")


if __name__ == "__main__":
    # Local execution unit-test validation check
    evaluator = VelocityEvaluator(output_dir="../results")

    y_true_mock = np.array([0.5, 0.8, 1.2, 0.9, 1.5, 1.0, 0.7])
    y_pred_mock = y_true_mock + np.random.normal(0, 0.08, size=len(y_true_mock))

    metrics = evaluator.calculate_metrics(y_true_mock, y_pred_mock)
    print("Testing Evaluator Calculations Result:")
    for metric, value in metrics.items():
        print(f"  {metric}: {value:.4f}")

    # Generate mock tracking dataframe for visual checking
    df_mock = pd.DataFrame(
        {
            "y_true": y_true_mock,
            "y_pred": y_pred_mock,
            "site_tag": [
                "castor_canada",
                "castor_canada",
                "arrow_gopro",
                "arrow_gopro",
                "brenta",
                "brenta",
                "brenta",
            ],
        }
    )
    evaluator.generate_validation_plot(df_mock)
