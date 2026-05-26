"""
Image preprocessing for river velocity estimation.
Handles stabilization, enhancement, and ROI selection.
"""

from pathlib import Path

import cv2
import numpy as np
from typing import Tuple, Optional, List
import logging

logger = logging.getLogger(__name__)


class VideoPreprocessor:
    """Preprocesses video frames for velocity estimation."""

    def __init__(self, resize_dim: Optional[Tuple[int, int]] = None):
        """
        Initialize preprocessor.

        Args:
            resize_dim: Optional (width, height) to resize frames
        """
        self.resize_dim = resize_dim
        # Initialize ORB detector once to save memory overhead in loops
        self.orb = cv2.ORB_create(nfeatures=1500)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    def enhance_contrast(self, frame: np.ndarray) -> np.ndarray:
        """
        Enhance frame contrast using CLAHE.
        """
        if len(frame.shape) == 3:
            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
            l = clahe.apply(l)
            return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
        else:
            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
            return clahe.apply(frame)

    def denoise(self, frame: np.ndarray) -> np.ndarray:
        """
        Lightweight edge-preserving smoothing. Replacing non-local means
        to avoid deleting high-frequency tracer particles (seeds).
        """
        # Bilateral filtering smooths out low-contrast noise while preserving crisp particle boundaries
        return cv2.bilateralFilter(frame, d=5, sigmaColor=50, sigmaSpace=50)

    def select_roi(
        self, frame: np.ndarray, roi: Optional[Tuple[int, int, int, int]] = None
    ) -> np.ndarray:
        """
        Select region of interest (x, y, width, height).
        """
        if roi is None:
            h, w = frame.shape[:2]
            roi = (int(w * 0.1), int(h * 0.1), int(w * 0.8), int(h * 0.8))

        x, y, width, height = roi
        return frame[y : y + height, x : x + width]

    def stabilize_frame(
        self,
        prev_frame: np.ndarray,
        curr_frame: np.ndarray,
        static_mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Stabilize frame relative to previous frame using keypoints found
        EXCLUSIVELY within a non-moving reference mask (e.g., river banks).

        Args:
            prev_frame: Previous video frame
            curr_frame: Current video frame
            static_mask: Binary mask (uint8) where 255 represents static terrain
                         (banks/bridges) and 0 represents moving water.
        """
        prev_gray = (
            cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
            if len(prev_frame.shape) == 3
            else prev_frame
        )
        curr_gray = (
            cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
            if len(curr_frame.shape) == 3
            else curr_frame
        )

        # Pass the static mask explicitly to prevent detecting moving water tracers!
        kp1, des1 = self.orb.detectAndCompute(prev_gray, mask=static_mask)
        kp2, des2 = self.orb.detectAndCompute(curr_gray, mask=static_mask)

        if des1 is None or des2 is None:
            return curr_frame, np.eye(3, dtype=np.float32)

        matches = self.bf.match(des1, des2)
        matches = sorted(matches, key=lambda x: x.distance)

        if len(matches) < 10:  # Higher threshold for geometric homography safety
            return curr_frame, np.eye(3, dtype=np.float32)

        # Pull best structural keypoints
        src_pts = np.float32([kp1[m.queryIdx].pt for m in matches[:60]]).reshape(
            -1, 1, 2
        )
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches[:60]]).reshape(
            -1, 1, 2
        )

        # Compute Homography with robust outlier rejection
        H, mask = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, 3.0)

        if H is None:
            return curr_frame, np.eye(3, dtype=np.float32)

        h, w = curr_frame.shape[:2]
        stabilized = cv2.warpPerspective(
            curr_frame, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT
        )

        return stabilized, H

    def preprocess_frame(
        self,
        frame: np.ndarray,
        enhance: bool = True,
        denoise_frame: bool = False,
        roi: Optional[Tuple[int, int, int, int]] = None,
    ) -> np.ndarray:
        """
        Apply fully ordered preprocessing pipeline.
        """
        processed = frame.copy()

        if self.resize_dim is not None:
            processed = cv2.resize(processed, self.resize_dim)

        if enhance:
            processed = self.enhance_contrast(processed)

        if denoise_frame:
            processed = self.denoise(processed)

        if roi is not None:
            processed = self.select_roi(processed, roi)

        return processed


if __name__ == "__main__":
    # Relative path execution fallback verification check
    import os
    import matplotlib.pyplot as plt

    # Adjust pathing dynamically for local run
    base_dir = Path("Dataset") if Path("Dataset").exists() else Path("../Dataset")
    video_path = base_dir / "1_Castor_Canada.mp4"

    cap = cv2.VideoCapture(str(video_path))
    ret, frame1 = cap.read()
    ret, frame2 = cap.read()
    cap.release()

    if ret:
        preprocessor = VideoPreprocessor()

        # Test 1: Full preprocessing pipeline execution
        # (Using a sample bounding crop matching the river center channel)
        sample_roi = (400, 200, 1200, 800)
        output_crop = preprocessor.preprocess_frame(
            frame1, enhance=True, denoise_frame=True, roi=sample_roi
        )

        # Test 2: Create a synthetic static mask for stabilization test
        # (Assuming the top left corner of Castor Canada contains the stationary concrete bridge pier)
        h, w = frame1.shape[:2]
        mock_static_mask = np.zeros((h, w), dtype=np.uint8)
        mock_static_mask[0:400, 0:400] = (
            255  # Exclusively match stationary bridge region
        )

        stabilized, H_matrix = preprocessor.stabilize_frame(
            frame1, frame2, static_mask=mock_static_mask
        )
        print("Successfully generated stabilization matrix H:\n", H_matrix)

        # Save validation visuals out cleanly
        out_dir = (
            Path("results/visualizations")
            if Path("results").exists()
            else Path("../results/visualizations")
        )
        out_dir.mkdir(parents=True, exist_ok=True)

        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        axes[0].imshow(cv2.cvtColor(frame1, cv2.COLOR_BGR2RGB))
        axes[0].set_title("Raw Native Input")
        axes[1].imshow(cv2.cvtColor(output_crop, cv2.COLOR_BGR2RGB))
        axes[1].set_title("Preprocessed Output (ROI + CLAHE)")
        plt.tight_layout()
        plt.savefig(out_dir / "preprocessing_demo.png", dpi=150)
        print(f"Saved execution demo frame mapping successfully to {out_dir.resolve()}")
