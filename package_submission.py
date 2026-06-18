#!/usr/bin/env python3
import os
import sys
import time
import zipfile
import subprocess

def get_running_pid():
    try:
        # Look for test_run.py process
        output = subprocess.check_output(["pgrep", "-f", "test_run.py"]).decode().strip()
        pids = [int(p) for p in output.split("\n") if p]
        return pids[0] if pids else None
    except subprocess.CalledProcessError:
        return None

def main():
    print("Waiting for mask generation process to complete...")
    
    # Wait for the background process
    while True:
        pid = get_running_pid()
        if not pid:
            break
        
        # Check if files are still updating
        try:
            # Get latest file in video_5
            files = sorted([f for f in os.listdir("./video_5") if f.startswith("mask_") and f.endswith(".png")])
            count = len(files)
            print(f"Process {pid} is running. Current mask count: {count}/4170")
        except Exception:
            pass
            
        time.sleep(15)
        
    print("\nMask generation completed! Running final evaluation...")
    
    # Run evaluation script
    try:
        eval_output = subprocess.check_output([sys.executable, "evaluate_test_results.py"]).decode()
        print(eval_output)
    except subprocess.CalledProcessError as e:
        print(f"Error running evaluation: {e}")
        
    print("\nPackaging final submission ZIP file...")
    
    zip_filename = "submission.zip"
    if os.path.exists(zip_filename):
        os.remove(zip_filename)
        
    # We want to package:
    # 1. video_5/ directory with the generated masks
    # 2. pcdl/ source code directory
    # 3. requirements.txt
    # 4. README.md
    # 5. team_info.txt
    # 6. technical_report.md
    # 7. main.py
    # 8. model.pth
    
    files_to_zip = [
        "requirements.txt",
        "README.md",
        "team_info.txt",
        "technical_report.md",
        "main.py",
        "model.pth"
    ]
    
    dirs_to_zip = [
        "pcdl",
        "video_5"
    ]
    
    with zipfile.ZipFile(zip_filename, "w", zipfile.ZIP_DEFLATED) as zip_file:
        # Write individual files
        for f in files_to_zip:
            if os.path.exists(f):
                zip_file.write(f)
                print(f"Added {f} to ZIP.")
            else:
                print(f"Warning: {f} not found!")
                
        # Write directories
        for d in dirs_to_zip:
            if os.path.exists(d):
                for root, _, filenames in os.walk(d):
                    for filename in filenames:
                        # Exclude cache files
                        if "__pycache__" in root or filename.endswith(".pyc"):
                            continue
                        filepath = os.path.join(root, filename)
                        # Store path relative to project root
                        relpath = os.path.relpath(filepath, ".")
                        zip_file.write(filepath, relpath)
                print(f"Added directory {d} to ZIP.")
            else:
                print(f"Warning: directory {d} not found!")
                
    print(f"\nSuccessfully created {zip_filename}!")
    
if __name__ == "__main__":
    main()
