"""
Calibration and Cross-Validation Evaluation Utilities.
Optimizes site-specific spatial scaling factors to translate pixel fields to m/s.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class SiteCalibrator:
    """Manages site-specific spatial calibrations and performance evaluation metrics."""

    def __init__(self):
        """Initializes calibration tracker."""
        # Maps site string tags to their optimized pixels_per_meter values
        self.site_scales: Dict[str, float] = {}

    def parse_site_tag(self, video_name: str) -> str:
        """
        Extracts the foundational location identifier to group shared scales.
        e.g., '1_Castor_Canada.mp4' -> 'Castor_Canada'
              'Arrow_GoPro_Seeded_Stabilised.avi' -> 'Arrow_GoPro'
        """
        name = video_name.lower()
        if "castor_canada" in name:
            return "castor_canada"
        elif "arrow_gopro" in name:
            return "arrow_gopro"
        elif "arrow_uas" in name:
            return "arrow_uas"
        elif "brenta" in name:
            return "brenta"
        elif "riverbradano" in name:
            return "riverbradano"
        else:
            # Fallback to base filename root if it's a standalone unique river
            return video_name.split(".")[0].lower()

    def optimize_site_scale(
        self,
        mean_pixel_velocities: List[float],
        fps_list: List[float],
        ground_truths: List[float],
    ) -> float:
        """
        Finds the optimal pixels_per_meter coefficient using an analytical
        least-squares approach matching:
        ground_truth_ms = (pixel_velocity * fps) / pixels_per_meter
        """
        pixel_fps_products = np.array(mean_pixel_velocities) * np.array(fps_list)
        true_velocities = np.array(ground_truths)

        # Avoid division by zero safety constraint
        if len(true_velocities) == 0 or np.all(true_velocities == 0):
            return 1.0

        # Linear algebra representation: A * pixels_per_meter = b
        # where A = true_velocities, b = pixel_fps_products
        A = true_velocities.reshape(-1, 1)
        b = pixel_fps_products

        scale, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        optimized_ppm = float(scale[0])

        # Edge safety fallback case
        return optimized_ppm if optimized_ppm > 0 else 1.0

    def compute_evaluation_metrics(
        self, y_true: np.ndarray, y_pred: np.ndarray
    ) -> Dict[str, float]:
        """Calculates standard scientific verification metrics for reporting."""
        y_true, y_pred = np.array(y_true), np.array(y_pred)
        errors = y_pred - y_true

        rmse = float(np.sqrt(np.mean(errors**2)))
        mae = float(np.mean(np.abs(errors)))

        # Calculate R² coefficient
        ss_res = np.sum(errors**2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        r_squared = float(1.0 - (ss_res / ss_tot)) if ss_tot > 0 else 0.0

        return {"rmse": rmse, "mae": mae, "r_squared": r_squared}


# Verification simulation setup execution
if __name__ == "__main__":
    calibrator = SiteCalibrator()

    # Let's mock a multi-video site profile tracking setup (e.g., 3 Castor Canada videos)
    # Video 1 & 2 are used for training calibration, Video 3 is left out as unseen test data
    mock_train_pixel_vels = [2.5, 4.2]  # px/frame
    mock_train_fps = [20.0, 20.0]
    mock_train_gt = [0.413, 0.68]  # m/s

    # 1. Optimize scale parameter for this grouping profile
    site_key = calibrator.parse_site_tag("1_Castor_Canada.mp4")
    optimized_scale = calibrator.optimize_site_scale(
        mock_train_pixel_vels, mock_train_fps, mock_train_gt
    )
    calibrator.site_scales[site_key] = optimized_scale
    print(
        f"Optimized Spatial scale parameter for '{site_key}': {optimized_scale:.3f} pixels/meter"
    )

    # 2. Test performance validation against an unseen video configuration
    unseen_test_pixel_vel = 3.1
    unseen_test_fps = 20.0
    unseen_test_gt = 0.51

    # Conversion processing step
    predicted_ms = (unseen_test_pixel_vel * unseen_test_fps) / calibrator.site_scales[
        site_key
    ]
    print(
        f"Unseen Video Ground Truth: {unseen_test_gt} m/s | Estimated: {predicted_ms:.3f} m/s"
    )

    # 3. Output metric validation run
    metrics = calibrator.compute_evaluation_metrics([unseen_test_gt], [predicted_ms])
    print("Test Evaluation Matrix Results:", metrics)
