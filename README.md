# Robust Chair Counter (CPU-only package)

This package contains a robust, modular pipeline to count unique chairs in a video where the camera moves.
It uses detection (YOLOv8), short-term tracking (StrongSORT adapter or IoU fallback), DINOv2 embeddings, 
SuperPoint+SuperGlue (or ORB fallback) for homography registration, and FAISS for embedding search & merging.

## Files included
- `main.py` - main pipeline entry point (run `python main.py --video /path/to/video.mp4`)
- `install_helper.py` - helper script to install requirements and download YOLO weights
- `requirements.txt` - CPU-only Python dependencies
- Other optional wrappers can be installed separately (StrongSORT, SuperPoint wrapper).

## Quick setup (recommended)
```
python install_helper.py
python main.py --video path/to/video.mp4 --out ./out
```

## Notes
- This package is CPU-first. It will run on CPU but is slower than GPU-accelerated setups.
- For best SuperPoint+SuperGlue matching, install a SuperPoint wrapper and SuperGlue wrapper as described below.
- StrongSORT is optional and provides better short-term ID continuity. If not installed, a fallback IoU tracker is used.

## Optional installs
- StrongSORT: https://github.com/mikel-brostrom/strongsort
- SuperPoint+SuperGlue wrapper: look for `superpoint_superglue` packages or the MagicLeap repos:
  - https://github.com/magicleap/SuperPointPretrainedNetwork
  - https://github.com/magicleap/SuperGluePretrainedNetwork