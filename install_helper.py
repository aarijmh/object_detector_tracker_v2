#!/usr/bin/env python3
"""install_helper.py
CPU-only install helper. This script will:
 - Optionally create a virtualenv (recommended)
 - Install requirements from requirements.txt using pip
 - Download recommended model weights (YOLOv8 small default)
 - Print next steps for the user

Note: this script invokes pip; run it from a terminal where you have privileges.
"""
import os, subprocess, sys, venv, shutil, pathlib, urllib.request, tarfile

ROOT = os.path.dirname(__file__)
REQ = os.path.join(ROOT, 'requirements.txt')
VENV_DIR = os.path.join(ROOT, 'venv')

def run_cmd(cmd, shell=False):
    print('RUN:', ' '.join(cmd) if isinstance(cmd, (list,tuple)) else cmd)
    subprocess.check_call(cmd, shell=shell)

def create_venv():
    print('Creating virtualenv at ./venv ...')
    venv.create(VENV_DIR, with_pip=True)
    print('Virtualenv created. Activate it with: source venv/bin/activate (Linux/macOS) or venv\\Scripts\\activate (Windows)')

def pip_install_requirements():
    print('Installing requirements from requirements.txt ...')
    run_cmd([sys.executable, '-m', 'pip', 'install', '--upgrade', 'pip'])
    run_cmd([sys.executable, '-m', 'pip', 'install', '-r', REQ])

def download_yolo_weights():
    # Ultralytics will auto-download many models, but provide a helper to fetch yolov8n if absent
    import urllib.request, os
    target = os.path.join(ROOT, 'yolov8n.pt')
    if os.path.exists(target):
        print('yolov8n.pt already exists')
        return
    print('Downloading yolov8n.pt (small YOLOv8) ... (this may take a while)')
    url = 'https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt'
    urllib.request.urlretrieve(url, target)
    print('Saved to', target)

def main():
    print('CPU-only install helper')
    # 1) Optionally create venv
    ans = input('Create virtualenv in ./venv? [y/N]: ').strip().lower()
    if ans == 'y':
        create_venv()
    # 2) Install pip requirements
    pip_install_requirements()
    # 3) Download YOLO weights
    try:
        download_yolo_weights()
    except Exception as e:
        print('Could not auto-download YOLO weights:', e)
    print('\\nSetup finished. Next:')
    print(' - Run: python main.py --video path/to/video.mp4 --out ./outdir')
    print(' - If you want StrongSORT or SuperPoint wrappers, install instructions are in README.md')

if __name__ == '__main__':
    main()
