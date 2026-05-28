"""Main pipeline and CLI."""

import cv2
import torch
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import logging
import argparse

from config import *
from data import VideoDataset
from model import VelocityEstimator
from utils import VideoPreprocessor, SiteCalibrator, VelocityEvaluator

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


class Pipeline:
    """Complete velocity estimation pipeline."""

    def __init__(
        self, data_dir: str, validation_file: str, output_dir: str = RESULTS_DIR
    ):
        self.dataset = VideoDataset(data_dir, validation_file)
        self.preprocessor = VideoPreprocessor(TARGET_RESOLUTION, CROP_RATIO)
        self.calibrator = SiteCalibrator()
        self.evaluator = VelocityEvaluator(output_dir)
        self.output_dir = Path(output_dir)

        self.raw_results = {}
        self.final_results = []

    def run(self, max_frames: int = MAX_FRAMES_PER_VIDEO):
        """Execute full pipeline."""
        logging.info(f"Processing {len(self.dataset.video_files)} videos...")

        for video_path in self.dataset.video_files:
            video_name = video_path.name
            props = self.dataset.get_video_properties(video_path)

            # FPS correction
            fps = FPS_OVERRIDES.get(video_name, props["fps"])
            if video_name in FPS_OVERRIDES:
                logging.warning(
                    f"FPS corrected for {video_name}: {props['fps']:.1f} → {fps:.1f}"
                )

            # Method selection
            method = "openpiv" if "seeded" in video_name.lower() else "raft"
            estimator = VelocityEstimator(method, DEVICE)

            # Process frames
            cap = cv2.VideoCapture(str(video_path))
            ret, prev = cap.read()
            if not ret:
                continue

            prev = self.preprocessor.preprocess_frame(prev, ENHANCE_CONTRAST)
            scale_correction = props["width"] / TARGET_RESOLUTION[0]

            displacements = []
            limit = max_frames or props["frame_count"]

            for _ in tqdm(
                range(limit - 1), desc=f"[{method.upper()}] {video_name[:20]}"
            ):
                ret, curr = cap.read()
                if not ret:
                    break

                curr = self.preprocessor.preprocess_frame(curr, ENHANCE_CONTRAST)
                flow = estimator.estimate_velocity(prev, curr, 1.0, 1.0)
                displacements.append(flow["mean_velocity_ms"] * scale_correction)
                prev = curr

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            cap.release()

            if displacements:
                self.raw_results[video_name] = {
                    "video_name": video_name,
                    "site_tag": self.calibrator.parse_site_tag(video_name),
                    "mean_px_frame": float(np.mean(displacements)),
                    "fps": fps,
                    "ground_truth_ms": self.dataset.get_ground_truth(video_name),
                }

        # Cross-validation
        self._cross_validate()

        # Export results
        df = pd.DataFrame(self.final_results)
        df.to_csv(self.output_dir / "results.csv", index=False)

        metrics = self.evaluator.calculate_metrics(
            df["y_true"].values, df["y_pred"].values
        )
        self.evaluator.plot_results(df)

        print(f"\n{'='*60}")
        print(f"R² = {metrics['r2']:.4f} | MAE = {metrics['mae']:.4f} m/s")
        print(f"{'='*60}\n")

        return df, metrics

    def _cross_validate(self):
        """Leave-one-out cross-validation."""
        df = pd.DataFrame(self.raw_results.values())
        df = df.dropna(subset=["ground_truth_ms"])

        for site in df["site_tag"].unique():
            site_df = df[df["site_tag"] == site].reset_index(drop=True)

            for i in range(len(site_df)):
                test = site_df.iloc[i]
                train = site_df.drop(index=i)

                if len(train) == 0:
                    scale = self.calibrator.optimize_site_scale(
                        [test["mean_px_frame"]],
                        [test["fps"]],
                        [test["ground_truth_ms"]],
                    )
                else:
                    scale = self.calibrator.optimize_site_scale(
                        train["mean_px_frame"].tolist(),
                        train["fps"].tolist(),
                        train["ground_truth_ms"].tolist(),
                    )

                pred = (test["mean_px_frame"] * test["fps"]) / scale

                self.final_results.append(
                    {
                        "video_name": test["video_name"],
                        "site_tag": site,
                        "y_true": test["ground_truth_ms"],
                        "y_pred": pred,
                    }
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="Dataset")
    parser.add_argument("--validation", default="Dataset/Validation Numbers.ods")
    parser.add_argument("--output", default="results")
    parser.add_argument("--max-frames", type=int, default=100)
    args = parser.parse_args()

    pipeline = Pipeline(args.data_dir, args.validation, args.output)
    pipeline.run(args.max_frames)
