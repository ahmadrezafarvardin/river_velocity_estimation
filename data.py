"""Video dataset loading and ground truth management."""

import cv2
import pandas as pd
from pathlib import Path
import logging


class VideoDataset:
    """Manages video data and ground truth velocities."""

    def __init__(self, data_dir: str, validation_file: str):
        self.data_dir = Path(data_dir)
        self.validation_df = self._load_validation_data(Path(validation_file))
        self.video_files = self._get_video_files()

    def _load_validation_data(self, validation_file: Path) -> pd.DataFrame:
        """Load ground truth data from ODS/XLSX."""
        try:
            if validation_file.suffix == ".ods":
                df = pd.read_excel(validation_file, engine="odf")
            else:
                df = pd.read_excel(validation_file, engine="openpyxl")

            if "Real (m/s)" in df.columns:
                df["Real (m/s)"] = pd.to_numeric(df["Real (m/s)"], errors="coerce")

            logging.info(f"Loaded {len(df)} validation entries")
            return df
        except Exception as e:
            logging.error(f"Failed to load validation data: {e}")
            raise

    def _get_video_files(self) -> list:
        """Get all video files."""
        videos = [
            p for p in self.data_dir.iterdir() if p.suffix.lower() in [".mp4", ".avi"]
        ]
        return sorted(videos)

    def get_ground_truth(self, video_name: str) -> float:
        """Get ground truth velocity for video."""
        base_name = Path(video_name).stem
        mask = self.validation_df["Name"] == base_name

        if mask.any():
            val = self.validation_df.loc[mask, "Real (m/s)"].iloc[0]
            return None if pd.isna(val) else float(val)
        return None

    def get_video_properties(self, video_path: Path) -> dict:
        """Extract video metadata."""
        cap = cv2.VideoCapture(str(video_path))
        props = {
            "fps": cap.get(cv2.CAP_PROP_FPS),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        }
        cap.release()
        return props
