"""
Data loading utilities for river velocity estimation.
Handles video loading and ground truth data management.
"""

import cv2
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, Dict, List
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VideoDataset:
    """Manages video data and ground truth velocities."""

    def __init__(self, data_dir: str, validation_file: str):
        """
        Initialize dataset.

        Args:
            data_dir: Path to directory containing videos
            validation_file: Path to validation data (ODS or XLSX)
        """
        self.data_dir = Path(data_dir)
        self.validation_df = self._load_validation_data(Path(validation_file))
        self.video_files = self._get_video_files()

    def _load_validation_data(self, validation_file: Path) -> pd.DataFrame:
        """Load and sanitize ground truth velocities."""
        try:
            if validation_file.suffix == ".ods":
                df = pd.read_excel(validation_file, engine="odf")
            else:
                df = pd.read_excel(validation_file, engine="openpyxl")

            logger.info(f"Loaded validation data with {len(df)} entries")

            # --- SANITIZATION STEP ---
            # Cast the ground truth velocity column to numeric, forcing hyphens ('-') to NaN
            if "Real (m/s)" in df.columns:
                df["Real (m/s)"] = pd.to_numeric(df["Real (m/s)"], errors="coerce")
            else:
                logger.warning(
                    "Expected column 'Real (m/s)' not found in sheet metadata."
                )

            return df
        except Exception as e:
            logger.error(f"Failed to load validation data: {e}")
            raise

    def _get_video_files(self) -> List[Path]:
        """Get list of all video files."""
        # Use lowercase checks to prevent skipping extensions like .MP4 or .AVI if present
        videos = [
            p for p in self.data_dir.iterdir() if p.suffix.lower() in [".mp4", ".avi"]
        ]
        logger.info(f"Found {len(videos)} video files")
        return sorted(videos)

    def get_ground_truth(self, video_name: str) -> Optional[float]:
        """
        Get ground truth velocity for a video.

        Args:
            video_name: Name of video file (e.g., '1_Castor_Canada.mp4' or 'Brenta1.avi')

        Returns:
            Ground truth velocity in m/s, or None if missing/unmeasured (NaN)
        """
        # Strip extension to match spreadsheet 'Name' format (e.g., '1_Castor_Canada.mp4' -> '1_Castor_Canada')
        base_name = Path(video_name).stem

        # Match against actual column name 'Name' identified in exploration
        mask = self.validation_df["Name"] == base_name

        if mask.any():
            val = self.validation_df.loc[mask, "Real (m/s)"].iloc[0]
            # Ensure it's a valid float and not a parsed pd.NA / np.nan
            if pd.isna(val):
                logger.warning(
                    f"Ground truth for {video_name} exists but is unmeasured (NaN)."
                )
                return None
            return float(val)

        logger.warning(
            f"No ground truth entry found for video match sequence: '{base_name}'"
        )
        return None

    def load_video(self, video_path: Path) -> cv2.VideoCapture:
        """Load video file stream."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise IOError(f"Cannot open video stream container: {video_path}")
        return cap

    def get_video_properties(self, video_path: Path) -> Dict:
        """Extract video metadata safely."""
        cap = self.load_video(video_path)
        props = {
            "fps": cap.get(cv2.CAP_PROP_FPS),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        }
        cap.release()
        return props


# Production testing execution block
if __name__ == "__main__":
    # Remember your script executes from within 'src/', so 'Dataset' is one level up
    dataset = VideoDataset(
        data_dir="../Dataset", validation_file="../Dataset/Validation Numbers.ods"
    )

    for video_file in dataset.video_files[:5]:
        print(f"\nTarget File: {video_file.name}")
        props = dataset.get_video_properties(video_file)
        print(f"Properties: {props}")
        gt_velocity = dataset.get_ground_truth(video_file.name)
        print(f"Ground Truth Surface Velocity: {gt_velocity} m/s")
