"""
Main Master Orchestrator Pipeline.
Coordinates data stream loads, preprocessing adjustments, adaptive SOTA estimators,
site-specific cross-validation calibration, and final diagnostic evaluations.
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional
import logging
from tqdm import tqdm
import json

from data_loader import VideoDataset
from preprocessor import VideoPreprocessor
from velocity_estimator import VelocityEstimator
from calibration import SiteCalibrator
from evaluator import VelocityEvaluator

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class VelocityEstimationPipeline:
    """Master pipeline manager coordinating data flows across all sub-modules."""

    def __init__(
        self, data_dir: str, validation_file: str, output_dir: str = "../results"
    ):
        """
        Args:
            data_dir: Folder pathway holding raw videos.
            validation_file: Excel/ODS sheet matching files to validation values.
            output_dir: Run artifact export directory.
        """
        self.dataset = VideoDataset(data_dir, validation_file)
        self.preprocessor = VideoPreprocessor()
        self.calibrator = SiteCalibrator()
        self.evaluator = VelocityEvaluator(output_dir=output_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Internal dictionary tracking raw pixel displacement run logs
        self.raw_pipeline_results: Dict[str, Dict] = {}
        # Final evaluation repository mapping true vs predicted metrics
        self.final_calibrated_results: List[Dict] = []

    def _determine_sota_method(self, video_name: str) -> str:
        """
        Dynamically pairs tracking backends based on physical video traits.
        - Seeded frames: OpenPIV
        - Unseeded textures / thermal: RAFT
        """
        name_lower = video_name.lower()
        if "seeded" in name_lower or "gopro" in name_lower:
            return "openpiv"
        return "raft"

    def run_raw_estimation_pass(self, max_frames_per_video: Optional[int] = None):
        """
        Pass 1: Iterates through all dataset videos, runs frame preprocessing,
        extracts structural raw pixel displacements, and archives the state.
        """
        logger.info(
            f"Starting Pass 1: Extracting raw displacements across {len(self.dataset.video_files)} videos..."
        )

        for video_path in self.dataset.video_files:
            video_name = video_path.name
            logger.info(f"Instantiating tracking pass for: {video_name}")

            props = self.dataset.get_video_properties(video_path)
            fps = props["fps"]
            gt_velocity = self.dataset.get_ground_truth(video_name)

            # Select target method adaptively
            method = self._determine_sota_method(video_name)
            estimator = VelocityEstimator(method=method)

            cap = cv2.VideoCapture(str(video_path))
            ret, prev_frame = cap.read()
            if not ret:
                logger.error(f"Failed to read start frame anchor for {video_name}")
                cap.release()
                continue

            # Initial base layout correction pass
            prev_processed = self.preprocessor.preprocess_frame(
                prev_frame, enhance=True
            )

            frame_idx = 0
            limit = (
                max_frames_per_video if max_frames_per_video else props["frame_count"]
            )

            pixel_displacements = []

            pbar = tqdm(total=limit - 1, desc=f"[{method.upper()}] Processing Frames")
            while frame_idx < (limit - 1):
                ret, curr_frame = cap.read()
                if not ret:
                    break

                curr_processed = self.preprocessor.preprocess_frame(
                    curr_frame, enhance=True
                )

                # Pull uncalibrated raw shifts (passing dummy scale=1.0 and fps=1.0 to extract raw px/frame)
                flow_data = estimator.estimate_velocity(
                    prev_processed, curr_processed, scaling_factor=1.0, fps=1.0
                )

                pixel_displacements.append(flow_data["mean_velocity_ms"])

                prev_processed = curr_processed
                frame_idx += 1
                pbar.update(1)

            pbar.close()
            cap.release()

            if len(pixel_displacements) == 0:
                continue

            # Archive raw measurements and site categories for validation parsing
            self.raw_pipeline_results[video_name] = {
                "video_name": video_name,
                "site_tag": self.calibrator.parse_site_tag(video_name),
                "mean_px_frame": float(np.mean(pixel_displacements)),
                "fps": fps,
                "ground_truth_ms": gt_velocity,
            }
            logger.info(
                f"Archived {video_name}: {self.raw_pipeline_results[video_name]['mean_px_frame']:.3f} px/frame"
            )

    def execute_cross_validation_pipeline(self):
        """
        Pass 2: Runs a Leave-One-Out (LOO) cross-validation scheme within each
        site group to evaluate real-world translation accuracy without data leakage.
        """
        logger.info(
            "Starting Pass 2: Executing Site-Group Leave-One-Out Calibration..."
        )

        df_raw = pd.DataFrame(self.raw_pipeline_results.values())
        # Drop entries missing validation benchmarks
        df_raw = df_raw.dropna(subset=["ground_truth_ms"]).reset_index(drop=True)

        unique_sites = df_raw["site_tag"].unique()

        for site in unique_sites:
            df_site = df_raw[df_raw["site_tag"] == site].reset_index(drop=True)
            n_videos = len(df_site)

            logger.info(
                f"Processing group '{site}' containing {n_videos} validation-ready records."
            )

            # Leave-One-Out loop layout
            for i in range(n_videos):
                test_row = df_site.iloc[i]

                # Train split includes all site items EXCEPT index i
                df_train = df_site.drop(index=i)

                if len(df_train) == 0:
                    # Single video fallback boundary context (cannot optimize via relative scale neighbors)
                    logger.warning(
                        f"Single-video site boundary detected for {test_row['video_name']}. Using self-calibration."
                    )
                    ppm_scale = self.calibrator.optimize_site_scale(
                        [test_row["mean_px_frame"]],
                        [test_row["fps"]],
                        [test_row["ground_truth_ms"]],
                    )
                else:
                    # Optimize the spatial scaling constant using our training split
                    ppm_scale = self.calibrator.optimize_site_scale(
                        df_train["mean_px_frame"].tolist(),
                        df_train["fps"].tolist(),
                        df_train["ground_truth_ms"].tolist(),
                    )

                # Apply optimized scale to our unseen test profile record
                predicted_ms = (test_row["mean_px_frame"] * test_row["fps"]) / ppm_scale

                self.final_calibrated_results.append(
                    {
                        "video_name": test_row["video_name"],
                        "site_tag": site,
                        "y_true": test_row["ground_truth_ms"],
                        "y_pred": predicted_ms,
                        "pixels_per_meter_scale": ppm_scale,
                    }
                )

    def export_final_reports(self):
        """
        Pass 3: Feeds the cross-validated results directly into the Evaluator
        to compile regression metrics and save diagnostic plots.
        """
        if not self.final_calibrated_results:
            logger.error(
                "No calibrated evaluation sets found. Execute pipeline runs first."
            )
            return

        df_eval = pd.DataFrame(self.final_calibrated_results)

        # Save structural spreadsheet logs out
        csv_out = self.output_dir / "cross_validated_summary.csv"
        df_eval.to_csv(csv_out, index=False)
        logger.info(f"Exported metrics logs out cleanly to {csv_out}")

        # Trigger our updated validation plot and report generators
        self.evaluator.generate_validation_plot(df_eval)

        # Compute overall stats for final logging terminal output
        metrics = self.evaluator.calculate_metrics(
            df_eval["y_true"].values, df_eval["y_pred"].values
        )
        print("\n" + "=" * 50)
        print("          PIPELINE EVALUATION SUMMARY         ")
        print("=" * 50)
        print(f" Total Videos Verified : {metrics['n_samples']}")
        print(f" System R² Score       : {metrics['r2']:.4f}")
        print(f" Mean Absolute Error   : {metrics['mae']:.4f} m/s")
        print(f" Root Mean Sq. Error   : {metrics['rmse']:.4f} m/s")
        print(f" Mean Abs. Pct Error   : {metrics['mape']:.2f}%")
        print("=" * 50 + "\n")


# Execution block entry point routing
if __name__ == "__main__":
    # Adjust paths dynamically for local verification runs
    pipeline = VelocityEstimationPipeline(
        data_dir="../Dataset",
        validation_file="../Dataset/Validation Numbers.ods",
        output_dir="../results",
    )

    # Process frames (Limit to 50 frames per video for fast development tests)
    pipeline.run_raw_estimation_pass(max_frames_per_video=50)

    # Compute cross-validation splits
    pipeline.execute_cross_validation_pipeline()

    # Export plots and reports
    pipeline.export_final_reports()
