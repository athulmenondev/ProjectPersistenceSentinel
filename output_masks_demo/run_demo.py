import sys, os
sys.path.insert(0, '..')
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from pcdl.pipeline import generate_mask
import cv2
import numpy as np

print("Running generate_mask(p=5, c=8, video=demo_video.mp4)...")
generate_mask(p=5, c=8, video_path='demo_video.mp4')

masks = sorted(os.listdir('output_masks'))
print(f"\nTotal masks saved: {len(masks)}")
print(f"First mask : {masks[0]}")
print(f"Last mask  : {masks[-1]}")
print()
print("Per-second detection report:")
print(f"  {'Second':<8} {'Mask File':<18} {'Active px':<12} Status")
print("  " + "-" * 65)
for i, fname in enumerate(masks):
    sec = i + 1
    m = cv2.imread(os.path.join('output_masks', fname), cv2.IMREAD_GRAYSCALE)
    active = int((m > 0).sum())
    if active > 0:
        status = "<<< PERSISTENT CHANGE DETECTED >>>"
    else:
        status = "blank  (no persistent change)"
    print(f"  s={sec:<6}  {fname:<18}  {active:<12}  {status}")
