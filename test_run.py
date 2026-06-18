#!/usr/bin/env python3
import os
import sys

# Ensure current directory is in path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from pcdl import generate_mask

def main():
    video_path = "data/dataset/test/video_5/video_5.mp4"
    if not os.path.exists(video_path):
        print(f"Error: {video_path} not found.")
        sys.exit(1)
        
    print(f"Running generate_mask on {video_path}...")
    generate_mask(p=60, c=90, video_path=video_path)
    print("Success!")

if __name__ == "__main__":
    main()
