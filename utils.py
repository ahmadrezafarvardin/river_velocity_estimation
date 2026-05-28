"""Utilities: preprocessing, calibration, evaluation."""

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from pathlib import Path


class VideoPreprocessor:
    """Frame preprocessing with resize and enhancement."""

    def __init__(self, resize_dim: tuple = (1280, 720), crop_ratio: float = 0.6):
        self.resize_dim = resize_dim
        self.crop_ratio = crop_ratio

    def preprocess_frame(self, frame: np.ndarray, enhance: bool = True) -> np.ndarray:
        """Crop, resize, and enhance frame."""
        # Crop top portion
        h = frame.shape[0]
        frame = frame[0 : int(h * self.crop_ratio), :]

        # Resize
        frame = cv2.resize(frame, self.resize_dim, interpolation=cv2.INTER_AREA)

        # CLAHE enhancement
        if enhance and len(frame.shape) == 3:
            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
            l = clahe.apply(l)
            frame = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

        return frame


class SiteCalibrator:
    """Site-specific calibration using least squares."""

    def parse_site_tag(self, video_name: str) -> str:
        """Extract site identifier."""
        name = video_name.lower()
        if "castor" in name:
            return "castor_canada"
        elif "arrow_gopro" in name:
            return "arrow_gopro"
        elif "arrow_uas" in name:
            return "arrow_uas"
        elif "brenta" in name:
            return "brenta"
        else:
            return video_name.split(".")[0].lower()

    def optimize_site_scale(
        self, pixel_vels: list, fps_list: list, ground_truths: list
    ) -> float:
        """Find optimal pixels_per_meter scale."""
        pixel_fps = np.array(pixel_vels) * np.array(fps_list)
        true_vels = np.array(ground_truths)

        if len(true_vels) == 0 or np.all(true_vels == 0):
            return 1.0

        A = true_vels.reshape(-1, 1)
        scale, _, _, _ = np.linalg.lstsq(A, pixel_fps, rcond=None)
        return float(scale[0]) if scale[0] > 0 else 1.0


class VelocityEvaluator:
    """Performance evaluation and visualization."""

    def __init__(self, output_dir: str = "results"):
        self.output_dir = Path(output_dir)
        self.viz_dir = self.output_dir / "visualizations"
        self.viz_dir.mkdir(parents=True, exist_ok=True)

    def calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
        """Calculate MAE, RMSE, MAPE, R²."""
        mask = np.isfinite(y_true) & np.isfinite(y_pred)
        y_true, y_pred = y_true[mask], y_pred[mask]

        if len(y_true) == 0:
            return {"mae": np.nan, "rmse": np.nan, "mape": np.nan, "r2": np.nan}

        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mape = (
            np.mean(np.abs((y_true - y_pred) / y_true)) * 100
            if np.all(y_true != 0)
            else np.nan
        )
        r2 = r2_score(y_true, y_pred) if len(y_true) > 1 else 0.0

        return {
            "mae": float(mae),
            "rmse": float(rmse),
            "mape": float(mape),
            "r2": float(r2),
            "n_samples": int(len(y_true)),
        }

    def plot_results(self, df: pd.DataFrame):
        """Generate validation scatter plot."""
        plt.figure(figsize=(10, 8))
        sns.scatterplot(
            data=df, x="y_true", y="y_pred", hue="site_tag", s=100, alpha=0.8
        )

        lims = [
            df[["y_true", "y_pred"]].min().min(),
            df[["y_true", "y_pred"]].max().max(),
        ]
        plt.plot(lims, lims, "r--", alpha=0.7, label="1:1 Line")

        metrics = self.calculate_metrics(df["y_true"].values, df["y_pred"].values)
        plt.text(
            0.05,
            0.95,
            f"R²={metrics['r2']:.3f}\nRMSE={metrics['rmse']:.3f}",
            transform=plt.gca().transAxes,
            bbox=dict(boxstyle="round", facecolor="wheat"),
        )

        plt.xlabel("Ground Truth (m/s)")
        plt.ylabel("Predicted (m/s)")
        plt.title("Velocity Estimation Results")
        plt.legend()
        plt.tight_layout()
        plt.savefig(self.viz_dir / "validation_plot.png", dpi=150)
        plt.close()
