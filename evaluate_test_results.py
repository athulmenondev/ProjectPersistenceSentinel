#!/usr/bin/env python3
import os
import sys
import cv2
import numpy as np

def get_gt_mask_name(t: float) -> str:
    # Ground truth mapping based on time t (seconds)
    if t < 153.0:
        return "mask1.png"
    elif t < 176.0:
        return "mask2.png"
    elif t < 183.0:
        return "mask3.png"
    elif t < 206.0:
        return "mask4.png"
    elif t < 244.0:
        return "mask5.png"
    elif t < 260.0:
        return "mask6.png"
    elif t < 274.0:
        return "mask7.png"
    elif t < 290.0:
        return "mask8.png"
    else:
        return "mask9.png"

def evaluate_metrics(pred: np.ndarray, gt: np.ndarray):
    pred_bin = (pred > 127)
    gt_bin = (gt > 127)
    
    tp = np.logical_and(pred_bin, gt_bin).sum()
    fp = np.logical_and(pred_bin, np.logical_not(gt_bin)).sum()
    fn = np.logical_and(np.logical_not(pred_bin), gt_bin).sum()
    tn = np.logical_and(np.logical_not(pred_bin), np.logical_not(gt_bin)).sum()
    
    return tp, fp, fn, tn

def main():
    pred_dir = "./video_5"
    gt_dir = "data/dataset/test/video_5"
    
    if not os.path.exists(pred_dir):
        print(f"Error: Prediction directory {pred_dir} does not exist.")
        sys.exit(1)
        
    print("Evaluating generated masks against ground truth...")
    
    # Get all prediction masks
    pred_files = sorted([f for f in os.listdir(pred_dir) if f.startswith("mask_") and f.endswith(".png")])
    if not pred_files:
        print("No prediction files found.")
        sys.exit(1)
        
    print(f"Found {len(pred_files)} prediction masks.")
    
    # Load ground truth files into cache to speed up
    gt_cache = {}
    for i in range(1, 10):
        name = f"mask{i}.png"
        path = os.path.join(gt_dir, name)
        if os.path.exists(path):
            # Read as grayscale
            gt_cache[name] = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        else:
            print(f"Warning: {path} not found.")
            
    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_tn = 0
    
    # We assume 10 FPS
    fps = 10.0
    
    per_frame_f1 = []
    
    for idx, f in enumerate(pred_files):
        # Frame index is 1-based or 0-based depending on naming
        # Our naming is mask_0001.png etc.
        frame_num = int(f.split("_")[1].split(".")[0])
        t = (frame_num - 1) / fps
        
        gt_name = get_gt_mask_name(t)
        if gt_name not in gt_cache:
            continue
            
        pred_path = os.path.join(pred_dir, f)
        pred_mask = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
        
        gt_mask = gt_cache[gt_name]
        
        # Ensure they have the same size
        if pred_mask.shape != gt_mask.shape:
            # Resize pred_mask to match gt
            pred_mask = cv2.resize(pred_mask, (gt_mask.shape[1], gt_mask.shape[0]), interpolation=cv2.INTER_NEAREST)
            
        tp, fp, fn, tn = evaluate_metrics(pred_mask, gt_mask)
        
        total_tp += tp
        total_fp += fp
        total_fn += fn
        total_tn += tn
        
        # Calculate per frame F1
        denom = (2 * tp + fp + fn)
        if denom > 0:
            f1 = (2 * tp) / denom
            per_frame_f1.append(f1)
        else:
            # If both are empty, F1 is 1.0
            if tp == 0 and fp == 0 and fn == 0:
                per_frame_f1.append(1.0)
            else:
                per_frame_f1.append(0.0)
                
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1_micro = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    iou_micro = total_tp / (total_tp + total_fp + total_fn) if (total_tp + total_fp + total_fn) > 0 else 0.0
    
    f1_macro = sum(per_frame_f1) / len(per_frame_f1) if per_frame_f1 else 0.0
    
    print("\n================ Evaluation Summary ================")
    print(f"Total Frames Evaluated: {len(per_frame_f1)}")
    print(f"Micro Precision:        {precision:.4f}")
    print(f"Micro Recall:           {recall:.4f}")
    print(f"Micro F1 Score:         {f1_micro:.4f}")
    print(f"Micro IoU:              {iou_micro:.4f}")
    print(f"Macro F1 Score:         {f1_macro:.4f}")
    print("=====================================================")

if __name__ == "__main__":
    main()
