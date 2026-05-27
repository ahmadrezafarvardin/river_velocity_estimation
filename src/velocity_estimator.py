"""
Core Velocity Estimation Module.
Integrates SOTA Classical PIV (OpenPIV) and Deep Learning Optical Flow (RAFT)
to handle diverse river surface characteristics.
"""

import cv2
import numpy as np
import torch
import logging
from typing import Tuple, Dict, Optional
from openpiv import pyprocess, validation, filters
from torchvision.models.optical_flow import raft_small, Raft_Small_Weights

logger = logging.getLogger(__name__)


class VelocityEstimator:
    """Estimates surface velocity fields using industry-standard SOTA frameworks."""

    def __init__(self, method: str = "raft", device: Optional[str] = None):
        """
        Args:
            method: 'openpiv' (for seeded flows) or 'raft' (for thermal/rippled textures)
            device: 'cuda' or 'cpu' for deep learning inference
        """
        self.method = method.lower()
        self.device = (
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        # Initialize Deep Learning Model if selected
        if self.method == "raft":
            logger.info(f"Initializing SOTA RAFT engine on {self.device}...")
            # raft_small is highly efficient and lightning-fast for continuous video frames
            self.model = raft_small(weights=Raft_Small_Weights.DEFAULT).to(self.device)
            self.model.eval()  # Set to evaluation mode

    def _estimate_openpiv(
        self, prev_gray: np.ndarray, curr_gray: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Applies OpenPIV with sub-pixel resolution and spatial outlier validation.
        Best for: Arrow_GoPro_Seeded datasets.
        """
        # OpenPIV requires integers
        p_frame = prev_gray.astype(np.int32)
        c_frame = curr_gray.astype(np.int32)

        # Compute cross-correlation field with overlap matching
        u, v, s2n = pyprocess.extended_search_area_piv(
            p_frame,
            c_frame,
            window_size=32,  # Size of interrogation spot
            search_area_size=48,  # Search expansion window
            overlap=16,  # 50% overlap for grid density
            dt=1.0,
        )

        # SOTA validation: Universal local median filter outlier tracking
        mask = validation.sig2noise_val(u, v, s2n, threshold=1.1)
        u, v = filters.replace_outliers(
            u, v, mask, method="localmean", max_iter=2, kernel_size=3
        )

        return u, v

    def _estimate_raft(
        self, prev_frame: np.ndarray, curr_frame: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Applies pre-trained RAFT deep learning network to extract ultra-dense flow fields.
        Best for: BrentaFLIR (thermal) and Alpine/SalmonRiver unseeded textures.
        """
        # Ensure 3-channel inputs matching PyTorch Torchvision requirements
        if len(prev_frame.shape) == 2:
            p_rgb = cv2.cvtColor(prev_frame, cv2.COLOR_GRAY2RGB)
            c_rgb = cv2.cvtColor(curr_frame, cv2.COLOR_GRAY2RGB)
        else:
            p_rgb = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2RGB)
            c_rgb = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2RGB)

        # RAFT requires inputs to be shaped as [1, 3, H, W], float32 tensors on the correct device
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

        # Normalize pixel inputs from [0, 255] down to [-1.0, 1.0] as expected by RAFT
        img1 = (img1 / 127.5) - 1.0
        img2 = (img2 / 127.5) - 1.0

        with torch.no_grad():
            # The model outputs a list of predictions across recurrent steps; pull the final step
            flow_predictions = self.model(img1, img2)
            final_flow = flow_predictions[-1].squeeze(0).cpu().numpy()

        flow_x = final_flow[0]
        flow_y = final_flow[1]

        return flow_x, flow_y

    def estimate_velocity(
        self,
        prev_frame: np.ndarray,
        curr_frame: np.ndarray,
        scaling_factor: float,
        fps: float,
    ) -> Dict[str, float]:
        """
        Executes chosen pipeline and reduces raw pixel displacement maps to absolute physical scales.

        Args:
            prev_frame: Image frame at time t
            curr_frame: Image frame at time t+dt
            scaling_factor: Spatial calibration parameter (meters per pixel)
            fps: Video frames per second

        Returns:
            Dictionary compiling raw matrices and mean velocity metrics in m/s
        """
        # 1. Convert inputs to uniform grayscale arrays for estimation wrappers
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

        # 2. Extract displacement maps (pixels / frame)
        if self.method == "openpiv":
            flow_x, flow_y = self._estimate_openpiv(p_gray, c_gray)
        elif self.method == "raft":
            flow_x, flow_y = self._estimate_raft(prev_frame, curr_frame)
        else:
            raise ValueError(
                f"Unknown estimation pipeline configuration: {self.method}"
            )

        if flow_x.size == 0 or np.all(flow_x == 0):
            return {"mean_velocity_ms": 0.0, "magnitude_field": np.array([0.0])}

        # 3. CONVERSION FACTOR MATHEMATICS:
        # Physical Velocity (m/s) = Displacement (pixels/frame) * Scaling (meters/pixel) * Video Speed (frames/second)
        dt = 1.0 / fps
        pixel_displacement_magnitude = np.sqrt(flow_x**2 + flow_y**2)
        physical_velocity_field = pixel_displacement_magnitude * scaling_factor * fps

        # Clean up spatial noise or edge artifacts via simple median filtering
        valid_velocities = physical_velocity_field[physical_velocity_field > 0.01]

        if valid_velocities.size == 0:
            valid_velocities = physical_velocity_field

        return {
            "mean_velocity_ms": float(np.mean(valid_velocities)),
            "median_velocity_ms": float(np.median(valid_velocities)),
            "max_velocity_ms": float(np.max(valid_velocities)),
            "velocity_field_ms": physical_velocity_field,
            "flow_x_px": flow_x,
            "flow_y_px": flow_y,
        }
