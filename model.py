"""Velocity estimation using RAFT and OpenPIV."""

import torch
import cv2
import numpy as np
from torchvision.models.optical_flow import raft_small, Raft_Small_Weights
from openpiv import pyprocess
import logging


class VelocityEstimator:
    """Estimates surface velocity using SOTA methods."""

    def __init__(self, method: str = "raft", device: str = "cuda"):
        self.method = method.lower()
        self.device = device if torch.cuda.is_available() else "cpu"

        if self.method == "raft":
            self.model = raft_small(weights=Raft_Small_Weights.DEFAULT).to(self.device)
            self.model.eval()
            logging.info(f"RAFT loaded on {self.device}")

    def _estimate_openpiv(self, prev_gray: np.ndarray, curr_gray: np.ndarray) -> tuple:
        """OpenPIV cross-correlation."""
        try:
            u, v, _ = pyprocess.extended_search_area_piv(
                prev_gray.astype(np.int32),
                curr_gray.astype(np.int32),
                window_size=32,
                search_area_size=48,
                overlap=16,
                dt=1.0,
            )
            u = np.nan_to_num(u, 0.0)
            v = np.nan_to_num(v, 0.0)
            return u, v
        except Exception as e:
            logging.error(f"OpenPIV error: {e}")
            return np.array([]), np.array([])

    def _estimate_raft(self, prev_frame: np.ndarray, curr_frame: np.ndarray) -> tuple:
        """RAFT deep learning optical flow."""
        # Convert to RGB tensors
        p_rgb = (
            cv2.cvtColor(prev_frame, cv2.COLOR_BGR2RGB)
            if len(prev_frame.shape) == 3
            else cv2.cvtColor(prev_frame, cv2.COLOR_GRAY2RGB)
        )
        c_rgb = (
            cv2.cvtColor(curr_frame, cv2.COLOR_BGR2RGB)
            if len(curr_frame.shape) == 3
            else cv2.cvtColor(curr_frame, cv2.COLOR_GRAY2RGB)
        )

        img1 = (
            torch.from_numpy(p_rgb)
            .permute(2, 0, 1)
            .float()
            .unsqueeze(0)
            .to(self.device)
        )
        img2 = (
            torch.from_numpy(c_rgb)
            .permute(2, 0, 1)
            .float()
            .unsqueeze(0)
            .to(self.device)
        )

        img1 = (img1 / 127.5) - 1.0
        img2 = (img2 / 127.5) - 1.0

        with torch.no_grad():
            flow = self.model(img1, img2)[-1].squeeze(0).cpu().numpy()

        return flow[0], flow[1]

    def estimate_velocity(
        self,
        prev_frame: np.ndarray,
        curr_frame: np.ndarray,
        scaling_factor: float,
        fps: float,
    ) -> dict:
        """Compute physical velocity from two frames."""
        p_gray = (
            cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
            if len(prev_frame.shape) == 3
            else prev_frame
        )
        c_gray = (
            cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
            if len(curr_frame.shape) == 3
            else curr_frame
        )

        if self.method == "openpiv":
            flow_x, flow_y = self._estimate_openpiv(p_gray, c_gray)
        else:
            flow_x, flow_y = self._estimate_raft(prev_frame, curr_frame)

        if flow_x.size == 0:
            return {"mean_velocity_ms": 0.0, "median_velocity_ms": 0.0}

        magnitude = np.sqrt(flow_x**2 + flow_y**2)
        physical_velocity = magnitude * scaling_factor * fps
        valid = physical_velocity[physical_velocity > 0.01]

        if valid.size == 0:
            valid = physical_velocity

        return {
            "mean_velocity_ms": float(np.mean(valid)),
            "median_velocity_ms": float(np.median(valid)),
            "flow_x_px": flow_x,
            "flow_y_px": flow_y,
        }
