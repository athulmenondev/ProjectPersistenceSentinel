"""
Temporal Persistence Engine

Filters out transient motion (cars, pedestrians) and keeps only persistent changes.
"""

import numpy as np
from typing import Optional


class TemporalFilter:
    """
    Temporal filter that tracks pixel persistence over time.

    A pixel is marked as "persistent change" only if it deviates from
    the background for K consecutive frames.
    """
    def __init__(self, width: int, height: int, k_frames_threshold: int, cooldown_frames: Optional[int] = None, dilation_size: int = 11, increment: int = 3, decay: int = 1):
        """
        Args:
            width: Width of input frames.
            height: Height of input frames.
            k_frames_threshold: Number of consecutive frames a pixel must be
                                active to be considered an encroachment.
            cooldown_frames: Number of consecutive frames after which the encroachment
                             becomes part of the background.
            dilation_size: Size of rectangular kernel used to dilate mask before persistence accumulation.
            increment: Value added to persistence matrix when pixel is active.
            decay: Value subtracted from persistence matrix when pixel is inactive.
        """
        self.width = width
        self.height = height
        self.k_frames = k_frames_threshold
        self.cooldown_frames = cooldown_frames
        self.dilation_size = dilation_size
        self.increment = increment
        self.decay = decay

        # Matrix to keep track of how many consecutive frames a pixel has been active
        self.persistence_matrix = np.zeros((height, width), dtype=np.int32)

    def reset(self):
        """Reset the persistence matrix (useful for new video sequences)."""
        self.persistence_matrix = np.zeros((self.height, self.width), dtype=np.int32)

    def process_frame(self, current_mask: np.ndarray) -> np.ndarray:
        """
        Process a single frame mask and return filtered persistent mask.

        Args:
            current_mask: Input mask (H, W) with values in [0, 1] or binary.

        Returns:
            Filtered mask where only persistent changes are marked.
        """
        import cv2
        # Apply a rectangular dilation to handle spatial jitter and ensure overlaps
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (self.dilation_size, self.dilation_size))
        dilated_mask = cv2.dilate(current_mask.astype(np.uint8), kernel)

        # Increment counter where mask is active; decay where inactive (capped at 0)
        self.persistence_matrix = np.where(
            dilated_mask > 0.5,
            self.persistence_matrix + self.increment,
            np.maximum(self.persistence_matrix - self.decay, 0)
        )

        # Output mask: 1 only where persistence >= threshold and < cooldown
        if self.cooldown_frames is not None:
            persistent_mask = np.logical_and(
                self.persistence_matrix >= self.k_frames,
                self.persistence_matrix < self.cooldown_frames
            ).astype(np.float32)
        else:
            persistent_mask = (self.persistence_matrix >= self.k_frames).astype(np.float32)

        return persistent_mask


def generate_mock_frame(frame_idx, width=100, height=100):
    """
    Utility: Simulates a probability mask from a spatial model.
    - A moving square representing a car/person (transient).
    - A stationary square representing a dropped bag (persistent, appears at frame 20).
    """
    frame = np.zeros((height, width))
    
    # 1. Transient Object (e.g., car moving across the screen)
    car_x = (frame_idx * 2) % width
    car_y = (10 + frame_idx) % height
    
    x_end = min(car_x + 10, width)
    y_end = min(car_y + 10, height)
    frame[car_y:y_end, car_x:x_end] = 1.0

    # 2. Persistent Object (e.g., dropped luggage)
    if frame_idx >= 20:
        box_x, box_y = 60, 40
        frame[box_y:box_y+8, box_x:box_x+8] = 1.0
        
    return frame
