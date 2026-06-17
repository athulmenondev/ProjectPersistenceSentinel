"""
Visualise the generate_mask output as a grid of thumbnails.
Saves: mask_grid.png
"""
import cv2
import numpy as np
import os

mask_dir = "output_masks"
video_path = "demo_video.mp4"

masks = sorted(f for f in os.listdir(mask_dir) if f.endswith(".png"))

# Load a few key frames from the video for context
cap = cv2.VideoCapture(video_path)
key_seconds = [1, 5, 9, 10, 11, 12]  # before, during, after detection
frame_imgs = {}
for s in key_seconds:
    cap.set(cv2.CAP_PROP_POS_MSEC, s * 1000)
    ret, f = cap.read()
    if ret:
        frame_imgs[s] = cv2.resize(f, (160, 120))
cap.release()

# Grid: each column = one second; row0 = video frame, row1 = mask
cell_w, cell_h = 160, 120
cols = len(key_seconds)
grid = np.zeros((cell_h * 2 + 60, cell_w * cols + 20, 3), dtype=np.uint8)
grid[:] = (30, 30, 30)

for ci, s in enumerate(key_seconds):
    x = 10 + ci * cell_w
    # Row 0: video frame
    if s in frame_imgs:
        f = frame_imgs[s]
        grid[10 : 10 + cell_h, x : x + cell_w] = f

    # Row 1: mask (grayscale → colorize: black=bg, green=detected)
    mask_name = f"mask_{s:04d}.png"
    mask_path = os.path.join(mask_dir, mask_name)
    if os.path.exists(mask_path):
        m = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        m_small = cv2.resize(m, (cell_w, cell_h))
        # Color: white → green for detected pixels
        colored = np.zeros((cell_h, cell_w, 3), dtype=np.uint8)
        colored[:, :, 1] = m_small  # green channel
        # Add grey where background (no detection)
        bg_mask = m_small == 0
        colored[bg_mask] = (40, 40, 40)
        grid[cell_h + 30 : cell_h + 30 + cell_h, x : x + cell_w] = colored

    # Label
    status = "DETECTED" if s in [9, 10, 11] else "blank"
    label = f"s={s}s  [{status}]"
    cv2.putText(grid, label, (x + 2, cell_h + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                (0, 255, 100) if "DETECTED" in status else (150, 150, 150), 1)

# Row labels
cv2.putText(grid, "Video Frame", (2, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
cv2.putText(grid, "Output Mask", (2, cell_h + 75), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

cv2.imwrite("mask_grid.png", grid)
print("Saved: mask_grid.png")
