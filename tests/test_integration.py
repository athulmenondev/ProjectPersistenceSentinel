#!/usr/bin/env python3
"""
Integration Test for PSCDL Pipeline

Tests that all four modules work together correctly.
Run: python test_integration.py
"""

import numpy as np
import torch


def test_module_1_io():
    """Test Athul's Video Preprocessor module."""
    print("Testing Module 1 (IO)... ", end="")

    from pcdl.io import VideoPreprocessor

    # Test with dummy data (no actual video needed)
    # We test the class structure and methods
    assert hasattr(VideoPreprocessor, 'preprocess_frame')
    assert hasattr(VideoPreprocessor, 'load_video')
    assert hasattr(VideoPreprocessor, '_convert_to_backend')

    # Test frame preprocessing
    dummy_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    preprocessor = VideoPreprocessor(input_dir="/tmp", output_size=(224, 224))
    processed = preprocessor.preprocess_frame(dummy_frame)

    assert processed.shape == (224, 224, 3), f"Expected (224, 224, 3), got {processed.shape}"
    assert 0.0 <= processed.min() <= 1.0, "Values should be normalized"

    print("PASSED")
    return True


def test_module_2_spatial():
    """Test Lekshmi's Spatial Segmentation model."""
    print("Testing Module 2 (Spatial)... ", end="")

    from pcdl.spatial import UNetModel, predict_mask, dice_loss

    # Create model
    model = UNetModel()

    # Test forward pass
    dummy_input = torch.randn(1, 3, 256, 256)
    output = model(dummy_input)

    assert output.shape == (1, 1, 256, 256), f"Expected (1, 1, 256, 256), got {output.shape}"
    prob_output = torch.sigmoid(output)
    assert prob_output.min() >= 0 and prob_output.max() <= 1, "Output should be sigmoid probabilities"

    # Test predict_mask function
    prob_map = predict_mask(model, dummy_input)
    assert prob_map.shape == (1, 1, 256, 256)

    # Test dice_loss
    target = torch.randint(0, 2, (1, 1, 256, 256)).float()
    loss = dice_loss(output, target)
    assert 0 <= loss <= 1, f"Loss should be in [0, 1], got {loss}"

    print("PASSED")
    return True


def test_module_3_temporal():
    """Test Jyotsna's Temporal Filter."""
    print("Testing Module 3 (Temporal)... ", end="")

    from pcdl.temporal import TemporalFilter

    # Create filter
    width, height = 100, 100
    k_threshold = 5
    engine = TemporalFilter(width, height, k_threshold)

    # Test with moving object (should be filtered out)
    for i in range(20):
        # Moving square
        mask = np.zeros((height, width))
        x = (i * 10) % width
        mask[10:20, x:x+10] = 1.0

        result = engine.process_frame(mask)

        # Moving object should NOT appear in persistent output
        assert result.max() == 0, "Transient object should be filtered out"

    # Reset and test with persistent object
    engine.reset()

    for i in range(k_threshold + 5):
        # Stationary square
        mask = np.zeros((height, width))
        mask[50:60, 50:60] = 1.0

        result = engine.process_frame(mask)

        # After k_threshold frames, persistent object should appear
        if i >= k_threshold:
            assert result.max() > 0, "Persistent object should be detected"

    print("PASSED")
    return True


def test_module_4_postprocess():
    """Test Goutham's Post-Processing module."""
    print("Testing Module 4 (Post-Processing)... ", end="")

    from pcdl.postprocess import MaskRefiner, pixel_f1, pixel_iou

    # Test MaskRefiner
    refiner = MaskRefiner(min_area=50, use_crf=False)

    # Create noisy probability map
    prob_map = np.random.rand(100, 100).astype(np.float32)
    refined = refiner.refine(prob_map)

    assert refined.shape == (100, 100)
    assert set(np.unique(refined)).issubset({0, 1}), "Output should be binary"

    # Test metrics
    pred = np.zeros((100, 100))
    pred[20:40, 20:40] = 1
    gt = np.zeros((100, 100))
    gt[20:40, 20:40] = 1

    f1 = pixel_f1(pred, gt)
    iou = pixel_iou(pred, gt)

    assert f1 == 1.0, f"Perfect match should give F1=1.0, got {f1}"
    assert iou == 1.0, f"Perfect match should give IoU=1.0, got {iou}"

    # Test with no overlap
    pred_empty = np.zeros((100, 100))
    f1_no_overlap = pixel_f1(pred_empty, pred)
    assert f1_no_overlap == 0.0, f"No overlap should give F1=0.0"

    print("PASSED")
    return True


def test_full_pipeline():
    """Test the complete integrated pipeline."""
    print("Testing Full Pipeline Integration... ", end="")

    from pcdl.pipeline import PersistenceSentinelPipeline

    # Initialize with untrained model (just testing structure)
    pipeline = PersistenceSentinelPipeline(
        model_path=None,
        k_frames_threshold=5,
        input_size=(256, 256),
        use_crf=False,
    )

    # Test process_frame with dummy frames
    dummy_frames = [
        np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        for _ in range(10)
    ]

    masks = pipeline.process_frames_batch(dummy_frames)

    assert len(masks) == 10, f"Expected 10 masks, got {len(masks)}"
    assert masks[0].shape == (480, 640), f"Mask shape mismatch"

    print("PASSED")
    return True


def test_generate_mask():
    """Test the core generate_mask() PSCDL deliverable on a synthetic video."""
    print("Testing generate_mask()... ", end="")

    import os
    import tempfile
    import shutil
    import cv2
    import numpy as np
    from pcdl.pipeline import generate_mask

    # --- Build a synthetic video ---
    # 30 seconds at 5 fps = 150 frames
    # Background: uniform gray (50, 50, 50)
    # From second 4 onwards: a white 60x60 box appears (persistent object)
    video_fps = 5
    video_duration = 30  # seconds
    frame_h, frame_w = 120, 160
    bg_color = (50, 50, 50)           # gray background
    box_color = (240, 240, 240)       # near-white box (bright difference)
    box_r = (40, 100, 30, 90)        # (x1, x2, y1, y2)

    tmp_dir = tempfile.mkdtemp()
    video_path = os.path.join(tmp_dir, "synthetic.mp4")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(video_path, fourcc, video_fps, (frame_w, frame_h))

    for frame_idx in range(video_fps * video_duration):
        t_sec = frame_idx / video_fps
        frame = np.full((frame_h, frame_w, 3), bg_color, dtype=np.uint8)
        if t_sec >= 4.0:  # object appears at second 4
            x1, x2, y1, y2 = box_r
            frame[y1:y2, x1:x2] = box_color
        writer.write(frame)

    writer.release()

    # --- Run generate_mask with small p and c so the test finishes fast ---
    # p=5: object at second 4 -> persistent at second 9
    # c=8: object assimilated at second 12 (4+8)
    old_cwd = os.getcwd()
    out_dir = os.path.join(tmp_dir, "output_masks")
    try:
        os.chdir(tmp_dir)  # generate_mask saves relative to cwd
        generate_mask(p=5, c=8, video_path=video_path)

        # --- Assertions ---
        assert os.path.isdir(out_dir), "output_masks directory was not created"

        mask_files = sorted(f for f in os.listdir(out_dir) if f.endswith(".png"))
        assert len(mask_files) >= video_duration, (
            f"Expected at least {video_duration} masks, got {len(mask_files)}"
        )

        # Masks should be named mask_NNNN.png
        assert mask_files[0] == "mask_0001.png", (
            f"First mask file should be mask_0001.png, got {mask_files[0]}"
        )

        # Early masks (before second p) should be fully black
        early_mask = cv2.imread(os.path.join(out_dir, "mask_0001.png"), cv2.IMREAD_GRAYSCALE)
        assert early_mask is not None, "Could not read mask_0001.png"
        assert early_mask.max() == 0, "mask_0001.png should be fully black (no persistence yet)"

        # All masks must be binary (only 0 and 255)
        for fname in mask_files:
            m = cv2.imread(os.path.join(out_dir, fname), cv2.IMREAD_GRAYSCALE)
            assert m is not None, f"Could not read {fname}"
            unique_vals = set(np.unique(m))
            assert unique_vals.issubset({0, 255}), (
                f"{fname} has non-binary values: {unique_vals}"
            )

        # Around second 9-11 the box region should be visible (persistence >= p=5)
        detection_mask = cv2.imread(
            os.path.join(out_dir, "mask_0010.png"), cv2.IMREAD_GRAYSCALE
        )
        if detection_mask is not None:
            x1, x2, y1, y2 = box_r
            roi = detection_mask[y1:y2, x1:x2]
            # At least some pixels in the box region should be 255
            assert roi.max() == 255, (
                "Box region should be detected as persistent at second 10"
            )

    finally:
        os.chdir(old_cwd)
        shutil.rmtree(tmp_dir, ignore_errors=True)

    print("PASSED")
    return True


def main():
    print("=" * 50)
    print("PSCDL Integration Tests")
    print("=" * 50)
    print()

    tests = [
        ("Module 1: IO Pipeline", test_module_1_io),
        ("Module 2: Spatial Model", test_module_2_spatial),
        ("Module 3: Temporal Filter", test_module_3_temporal),
        ("Module 4: Post-Processing", test_module_4_postprocess),
        ("Full Pipeline Integration", test_full_pipeline),
        ("generate_mask() Core Function", test_generate_mask),
    ]

    passed = 0
    failed = 0

    for name, test_fn in tests:
        try:
            if test_fn():
                passed += 1
        except Exception as e:
            print(f"FAILED: {e}")
            import traceback
            traceback.print_exc()
            failed += 1

    print()
    print("=" * 50)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 50)

    return failed == 0


if __name__ == "__main__":
    import sys
    sys.exit(0 if main() else 1)
