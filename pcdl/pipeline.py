"""
Persistence Sentinel Pipeline

Main orchestrator that connects all four modules:
    Athul (IO) → Lekshmi (Spatial) → Jyotsna (Temporal) → Goutham (Post-process)
"""

import torch
import numpy as np
import cv2
from typing import Optional, Tuple, List

from pcdl.io import VideoPreprocessor
from pcdl.spatial import UNetModel, predict_mask
from pcdl.temporal import TemporalFilter
from pcdl.postprocess import MaskRefiner


class PersistenceSentinelPipeline:
    """
    Complete PSCDL pipeline for persistent encroachment detection.

    Usage:
        pipeline = PersistenceSentinelPipeline(
            model_path="model.pth",
            k_frames_threshold=30,
            input_size=(256, 256)
        )
        masks = pipeline.process_video("video.mp4")
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        input_size: Tuple[int, int] = (256, 256),
        k_frames_threshold: int = 30,
        cooldown_frames: Optional[int] = None,
        fps: int = 10,
        backend: str = "torch",
        threshold: float = 0.2,
        min_area: int = 10,
        use_crf: bool = False,
        device: Optional[str] = None,
    ):
        """
        Args:
            model_path: Path to trained model weights (.pth file).
            input_size: (width, height) for frame resizing.
            k_frames_threshold: Frames needed for persistence detection.
            cooldown_frames: Frames after which persistent encroachment becomes background.
            fps: Target frames per second for extraction.
            backend: "torch", "tensorflow", or "numpy".
            threshold: Binarization threshold for masks.
            min_area: Minimum connected component area to keep.
            use_crf: Whether to use CRF edge refinement.
            device: "cuda", "cpu", or None (auto-detect).
        """
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        
        if self.device.type == "cpu":
            import os
            torch.set_num_threads(min(4, os.cpu_count() or 1))

        # Initialize spatial model
        self.model = UNetModel().to(self.device)
        if model_path is not None:
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            print(f"Loaded model weights from {model_path}")
        self.model.eval()
        
        # JIT trace the model for maximum inference performance on CPU/GPU
        try:
            example_input = torch.randn(1, 3, *input_size).to(self.device)
            self.model = torch.jit.trace(self.model, example_input)
            print("Successfully JIT-traced the spatial model for optimized CPU/GPU inference.")
        except Exception as e:
            print(f"Warning: Failed to JIT trace model: {e}. Falling back to standard model.")

        # Initialize temporal filter
        self.temporal_filter = TemporalFilter(
            width=input_size[0],
            height=input_size[1],
            k_frames_threshold=k_frames_threshold,
            cooldown_frames=cooldown_frames,
        )

        # Initialize post-processor
        self.refiner = MaskRefiner(
            min_area=min_area,
            use_crf=use_crf,
            threshold=threshold,
        )

        # Initialize preprocessor
        self.preprocessor: Optional[VideoPreprocessor] = None
        self.input_size = input_size
        self.fps = fps
        self.backend = backend

    def reset(self):
        """Reset temporal state for processing a new video."""
        self.temporal_filter.reset()

    def process_frame(
        self,
        frame: np.ndarray,
        return_prob_map: bool = False,
    ) -> np.ndarray:
        """
        Process a single frame through the complete pipeline.

        Args:
            frame: Input frame (H, W, 3) RGB, values [0, 255] or [0, 1].
            return_prob_map: If True, also return the probability map.

        Returns:
            Binary mask (H, W) with values {0, 1}.
        """
        original_h, original_w = frame.shape[:2]

        # Preprocess frame: resize first to optimize memory and speed
        frame_resized = cv2.resize(frame, self.input_size, interpolation=cv2.INTER_AREA)
        if frame_resized.max() > 1.0:
            frame_resized = frame_resized.astype(np.float32) / 255.0
        else:
            frame_resized = frame_resized.astype(np.float32)

        # Convert to tensor
        frame_tensor = torch.from_numpy(frame_resized).permute(2, 0, 1).unsqueeze(0).float().to(self.device)

        # 1. Spatial inference (Lekshmi's module)
        prob_map = predict_mask(self.model, frame_tensor)
        prob_map = prob_map.squeeze().cpu().numpy()

        # 2. Mask refinement (Goutham's module - stage 1)
        refined_mask = self.refiner.refine(prob_map, rgb_frame=(frame_resized * 255).astype(np.uint8))

        # 3. Temporal filtering (Jyotsna's module)
        final_mask = self.temporal_filter.process_frame(refined_mask)

        # Resize back to original size
        if final_mask.shape != (original_h, original_w):
            final_mask = cv2.resize(final_mask, (original_w, original_h), interpolation=cv2.INTER_NEAREST)

        if return_prob_map:
            return final_mask, prob_map
        return final_mask

    def process_video(
        self,
        video_path: str,
        output_dir: Optional[str] = None,
        verbose: bool = True,
    ) -> List[np.ndarray]:
        """
        Process an entire video file.

        Args:
            video_path: Path to .mp4 video file.
            output_dir: If provided, save masks to this directory.
            verbose: Print progress messages.

        Returns:
            List of binary masks, one per frame.
        """
        import os
        from pcdl.postprocess import export_mask

        # Reset temporal state
        self.reset()

        # Initialize preprocessor for this video
        self.preprocessor = VideoPreprocessor(
            input_dir=os.path.dirname(video_path),
            output_size=self.input_size,
            fps=self.fps,
            backend=self.backend,
        )

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        original_size = (
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )

        masks = []
        frame_idx = 0

        if verbose:
            print(f"Processing video: {video_path}")
            print(f"Original size: {original_size}, Target: {self.input_size}")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Process through pipeline
            mask = self.process_frame(frame_rgb)

            # Resize back to original if needed
            if mask.shape != original_size[::-1]:
                mask = cv2.resize(mask, original_size, interpolation=cv2.INTER_NEAREST)

            masks.append(mask)

            # Save if output directory specified
            if output_dir:
                export_mask(
                    mask,
                    os.path.join(output_dir, f"mask_{frame_idx:05d}.png"),
                )

            frame_idx += 1

            if verbose and frame_idx % 30 == 0:
                print(f"  Processed {frame_idx} frames...")

        cap.release()

        if verbose:
            print(f"Complete. Processed {frame_idx} frames.")

        return masks

    def process_frames_batch(
        self,
        frames: List[np.ndarray],
        return_prob_maps: bool = False,
    ) -> List[np.ndarray]:
        """
        Process a batch of frames (useful for testing or custom pipelines).

        Args:
            frames: List of RGB frames (H, W, 3).
            return_prob_maps: Also return intermediate probability maps.

        Returns:
            List of binary masks.
        """
        self.reset()
        masks = []
        prob_maps = [] if return_prob_maps else None

        for frame in frames:
            if return_prob_maps:
                mask, prob = self.process_frame(frame, return_prob_map=True)
                prob_maps.append(prob)
            else:
                mask = self.process_frame(frame)
            masks.append(mask)

        if return_prob_maps:
            return masks, prob_maps
        return masks


def run_demo(video_path: Optional[str] = None):
    """Run a demo of the pipeline."""
    print("=" * 60)
    print("Persistence Sentinel Pipeline Demo")
    print("=" * 60)

    pipeline = PersistenceSentinelPipeline(
        model_path=None,  # Will use untrained weights
        k_frames_threshold=30,
        input_size=(256, 256),
    )

    if video_path:
        print(f"\nProcessing video: {video_path}")
        masks = pipeline.process_video(video_path, output_dir=None)
        print(f"Generated {len(masks)} masks")
    else:
        print("\nNo video specified. Pipeline initialized and ready.")
        print("Usage: pipeline.process_video('path/to/video.mp4')")

    return pipeline


def generate_mask(p: int, c: int, video_path: str) -> List[np.ndarray]:
    """
    Generate persistent encroachment masks for a video.

    Args:
        p: Persistence threshold in seconds.
        c: Cooldown period in seconds.
        video_path: Path to the input .mp4 video file.

    Returns:
        List of generated binary masks.
    """
    # 1. Open video to get native FPS
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    native_fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    if native_fps <= 0:
        native_fps = 10.0 # Fallback to 10 FPS if video FPS cannot be read

    # 2. Calculate frame thresholds
    p_frames = int(round(p * native_fps))
    c_frames = int(round(c * native_fps))

    # 3. Find model path (relative to this file)
    import os
    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(os.path.dirname(current_dir), "model.pth")
    if not os.path.exists(model_path):
        model_path = None

    # 4. Initialize pipeline
    pipeline = PersistenceSentinelPipeline(
        model_path=model_path,
        k_frames_threshold=p_frames,
        cooldown_frames=c_frames,
        fps=int(round(native_fps)),
    )

    # 5. Determine output directory named after the video (e.g. Video1)
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    output_dir = os.path.join(".", video_name)
    os.makedirs(output_dir, exist_ok=True)

    # 6. Process the video
    cap = cv2.VideoCapture(video_path)
    original_size = (
        int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )

class LazyMaskList(list):
    """Memory-efficient list of masks that loads images from disk lazily."""
    def __init__(self, output_dir: str, num_frames: int, original_size: tuple):
        self._output_dir = output_dir
        self._num_frames = num_frames
        self._original_size = original_size
        super().__init__([None] * num_frames)

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return [self[i] for i in range(*idx.indices(self._num_frames))]
        
        if idx < 0:
            idx = self._num_frames + idx
        if idx < 0 or idx >= self._num_frames:
            raise IndexError("list index out of range")
            
        filename = os.path.join(self._output_dir, f"mask_{idx+1:04d}.png")
        if os.path.exists(filename):
            mask = cv2.imread(filename, cv2.IMREAD_GRAYSCALE)
            if mask is not None:
                return (mask > 127).astype(np.uint8)
        return np.zeros(self._original_size[::-1], dtype=np.uint8)

    def __iter__(self):
        for i in range(self._num_frames):
            yield self[i]

    def __len__(self):
        return self._num_frames

    def __repr__(self):
        return f"<LazyMaskList containing {self._num_frames} masks of size {self._original_size}>"


def generate_mask(p: int, c: int, video_path: str) -> List[np.ndarray]:
    """
    Generate persistent encroachment masks for a video.

    Args:
        p: Persistence threshold in seconds.
        c: Cooldown period in seconds.
        video_path: Path to the input .mp4 video file.

    Returns:
        List of generated binary masks.
    """
    # 1. Open video to get native FPS
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    native_fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    if native_fps <= 0:
        native_fps = 10.0 # Fallback to 10 FPS if video FPS cannot be read

    # 2. Calculate frame thresholds
    p_frames = int(round(p * native_fps))
    c_frames = int(round(c * native_fps))

    # 3. Find model path (relative to this file)
    import os
    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(os.path.dirname(current_dir), "model.pth")
    if not os.path.exists(model_path):
        model_path = None

    # 4. Initialize pipeline
    pipeline = PersistenceSentinelPipeline(
        model_path=model_path,
        k_frames_threshold=p_frames,
        cooldown_frames=c_frames,
        fps=int(round(native_fps)),
    )

    # 5. Determine output directory named after the video (e.g. Video1)
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    output_dir = os.path.join(".", video_name)
    os.makedirs(output_dir, exist_ok=True)

    # 6. Process the video
    cap = cv2.VideoCapture(video_path)
    original_size = (
        int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )

    frame_idx = 1 # 1-based indexing for mask filenames

    print(f"Generating masks for {video_path}...")
    print(f"p = {p}s ({p_frames} frames), c = {c}s ({c_frames} frames) at {native_fps:.2f} FPS")
    print(f"Output directory: {output_dir}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mask = pipeline.process_frame(frame_rgb)

        # Resize to original resolution (if not already done by process_frame)
        if mask.shape != original_size[::-1]:
            mask = cv2.resize(mask, original_size, interpolation=cv2.INTER_NEAREST)

        # Save mask as 4-digit 1-indexed png
        mask_filename = os.path.join(output_dir, f"mask_{frame_idx:04d}.png")
        cv2.imwrite(mask_filename, (mask * 255).astype(np.uint8))

        frame_idx += 1

    cap.release()
    print(f"Completed! Generated {frame_idx - 1} masks in {output_dir}/")
    return LazyMaskList(output_dir, frame_idx - 1, original_size)


if __name__ == "__main__":
    import sys
    video = sys.argv[1] if len(sys.argv) > 1 else None
    run_demo(video)
