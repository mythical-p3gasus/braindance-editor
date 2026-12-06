# Braindance Editor V19 — native Python desktop

V19 simplifies menu and HUD labels, with a consolidated installation: one `requirements.txt`, no shell or batch launchers. No HTTP server. Webcam, video, Kinect, stereo, model hot swapping, Gather particles, SLAM and Cyberpunk-style object detection are retained.

## Installation

Use Python 3.10–3.12 (3.12 recommended), preferably in a fresh virtual environment. Open a terminal in this folder.

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows, activate with `.venv\Scripts\activate` in Command Prompt, or `.venv\Scripts\Activate.ps1` in PowerShell. Activation is optional if you invoke the environment's Python executable directly.

### GPU acceleration (choose ONE if needed)

If a working GPU-enabled torch/torchvision pair is already installed in this environment, skip this step. Select a wheel build supported by your GPU, driver, OS and Python version. The following are matching pairs from https://pytorch.org/get-started/previous-versions/ .

AMD ROCm 7.1 (Linux):

```bash
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/rocm7.1
```

AMD ROCm 6.4 (Linux):

```bash
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/rocm6.4
```

NVIDIA CUDA 12.8 (Linux/Windows):

```bash
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
```

CPU-only wheels (Linux/Windows, optional if no compatible GPU):

```bash
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
```

macOS: use the default PyPI distribution (MPS where available). If replacing an incompatible existing torch build, use a fresh environment or uninstall torch and torchvision first. Do not install CUDA and ROCm into the same environment. `pip` cannot select a wheel index based on your GPU. The retained optional `install_dependencies.py --backend rocm7.1` (or `rocm6.4`, `cu128`, `cpu`, `auto`) is an alternative to the manual installation, not required. It runs pip for the complete requirements file after selecting a matching torch pair.

### Install everything and launch

```bash
python -m pip install -r requirements.txt
python main.py
```

This installs Python dependencies for PyTorch depth models, ONNX inference and quantization, SSDLite object detection, OpenCV stereo, Pygame/ModernGL rendering and Open3D TSDF. The selected compatible GPU wheel pair stays installed under normal pip installation (do not use `--upgrade` unless intending to update it). On a fresh environment without a GPU-specific preinstall, the generic command uses the default package index and does not guarantee ROCm/CUDA support. ONNX models use the CPU provider independently of OpenGL.

### Non-pip prerequisites

- Kinect v1 on Ubuntu: `sudo apt install libfreenect-dev libfreenect-bin`. Use a powered USB adapter and ensure USB permissions. The app calls the native library through ctypes; no Python freenect package is needed. On other platforms install a compatible libfreenect shared library or pass `--kinect-library PATH`.
- On Ubuntu, install `python3-tk` if the native video file chooser is unavailable. Tkinter belongs to the Python/OS distribution, not PyPI. Video drag/drop and `--video PATH` are alternatives.
- OpenGL requires a compatible graphics driver and display. ROCm/CUDA require compatible system drivers and hardware. The GPU and Kinect system packages cannot be installed through pip.
- Pretrained model weights are downloaded on first use, except ZipDepth and FastDepth INT8 as described below. Internet access is needed for initial downloads. No model weights are bundled.

## Quick starts

```bash
python main.py --demo --software
python main.py --camera-only
python main.py --model fastdepth --device cpu
python main.py --model depth-anything-v2-small --device cuda --precision fp16
python main.py --video recording.mp4 --model fastdepth
python main.py --source kinect --slam --vision
python main.py --model depth-anything-v2-metric-indoor-small --slam --vision --vision-device cpu
python main.py --source kinect --slam --slam-fusion tsdf --slam-voxel 0.02 --depth-fps 10
```

Use `python main.py --help` for all settings. The default renderer tries OpenGL and falls back to CPU. `--opengl` requires OpenGL, `--software` forces CPU. Default particle style is Gather circular, size 6 px, density 100%, no drift, black background, 1.6 s scatter, cloud width 960, stride 1, replay buffer 30 (also 30 SLAM snapshots). Gather square is also available. Depth palettes: Turbo, Viridis, Inferno, Plasma, Grayscale and Cyan. Thermal is simulated, not measured temperature.

## Depth models

Choose under ESC → Depth AI or with `--model`:

- `depth-anything-v2-small` (default), `depth-anything-v2-base`, `depth-anything-v2-large`
- `depth-anything-v2-metric-indoor-small`, `depth-anything-v2-metric-indoor-large`, `depth-anything-v2-metric-outdoor-large`, `depth-pro`
- `midas-small`, `zipdepth`
- `fastdepth`, `fastdepth-int8`, `depth-anything-v2-small-onnx`

Relative depth is in arbitrary units; metric models estimate meters but are not calibrated sensors. Depth Anything input dimensions align to multiples of 14, ZipDepth to multiples of 32; MiDaS and Depth Pro use their fixed transforms. `--infer-size`, `--depth-fps`, `--depth-smoothing` and `--onnx-threads` adjust performance. ONNX defaults to CPU; FP16/BF16 are optional for supported PyTorch GPU backends. Use FP32 if mixed precision fails.

### ZipDepth

```bash
git clone https://github.com/fabiotosi92/ZipDepth vendor/ZipDepth
python main.py --model zipdepth
```

Obtain the official `checkpoints/zipdepth_base.pth` from the upstream release if absent. Git/Git LFS, the upstream source and checkpoint are not pip packages. Use `--zipdepth-dir` and `--zipdepth-checkpoint` for custom locations. MiDaS uses the official PyTorch Hub repository and downloads its weights. Follow upstream instructions for any additional dependencies if upstream code changes.

### FastDepth INT8

Place representative indoor photos in `calibration/` (at least 10 readable images, ideally 100–500), then run:

```bash
python prepare_fastdepth.py --images calibration/
python main.py --model fastdepth-int8
```

The calibration utility creates a local quantized model. Gather's exact model is not bundled. `--onnx-model-path` overrides a compatible ONNX checkpoint. No calibration photos leave the PC.

### Stereo calibration

Use two rigidly mounted cameras with overlapping views. Collect at least 10, preferably 20+ matching checkerboard image pairs with identical filenames, resolution and varied board poses. Specify actual inner corner counts and square size in meters.

```bash
python calibrate_stereo.py --left cal/left --right cal/right --cols 9 --rows 6 --square-m .025 --output stereo_calibration.npz
python main.py --source stereo --camera 0 --right-camera 1 --stereo-calibration stereo_calibration.npz --stereo-algorithm sgbm --slam
```

## Controls and mapping

ESC opens/closes the animated settings menu (80% of previous width and height). Input supports Webcam, Video (Browse or drag/drop), Kinect, stereo and demo. Depth model and vision settings can hot-swap; live particle and palette settings need no restart. Camera, renderer and mapping configuration changes still restart the pipeline. The footer button reads Done, Hot Swap or Apply, with a separate notice describing any restart. Renderer Automatic tries OpenGL before CPU fallback; OpenGL requires hardware rendering. Inference device GPU selects the existing CUDA/ROCm backend. A successful depth model/input-size/checkpoint swap with SLAM enabled clears the incompatible map, replay history and viewpoint; export first. Failed swaps attempt to restore the previous backend.

- F: pause/resume published RGB-D and detection updates without resetting viewpoint.
- WASD/mouse: navigate (click viewport to capture mouse); V/C vertical motion; Shift faster movement; R reset viewpoint.
- T: cycle RGB/depth/thermal. G: switch Gather shape; H: scatter/gather; U: drift; B: background; brackets: density; +/-: size.
- Left/Right: browse replay frames (automatically pauses live); Q: toggle mouse capture; Space: pause or replay; P: export current point cloud to `exports/`.
- J: jump to tracked sensor pose; M or ESC → Mapping → Reset SLAM: clear map and replay, reset viewpoint (also works paused; F resumes); F11: fullscreen (driver dependent).

Enable SLAM in ESC → Mapping. Webcam/video AI, Kinect and calibrated stereo are supported. ORB/PnP RANSAC tracking, depth-scale correction, keyframe relocalization and voxel fusion build a persistent map; Open3D TSDF is selectable. Move slowly in a well-lit, textured scene. No global loop closure/pose graph or dynamic-object masking; accumulated drift is possible. Video loops/cuts may cause tracking loss. Single-frame depth cannot reconstruct unseen geometry.

Enable Object detection in ESC → Depth AI, or `--vision`. It runs in a separate worker (CPU default, 5 FPS, confidence threshold 0.5), with Cyberpunk-style detection brackets directly on the point cloud (no scanner inset). Short-baseline optical flow can transfer detections to a newer matched RGB-D frame; unreliable tracks are hidden. Available anchors are stored by replay frame. These are not persistent object tracks, true 3D bounding boxes or an occlusion-aware semantic map. Labels can be inaccurate. F freezes publication of both streams.

## Troubleshooting and tests

```bash
python -m pip check
python -u gpu_check.py --opengl
python -u kinect_check.py
python -u main.py --camera-only --status-interval 1
python -u main.py --demo --software
python -m unittest discover -s tests -v
```

PyTorch uses the `cuda` API for ROCm too. Check `torch.version.hip`, `torch.cuda.is_available()` and the compute probe; OpenGL acceleration is independent. For AMD Linux verify `rocminfo`, `lspci`, and access to `/dev/kfd` and `/dev/dri/renderD*`. If model inference fails on GPU, try `--device cpu` or `--model fastdepth`. If the webcam is black try `--camera 1`; raw RGB preview appears before inference. Use `--verbose` for every stage or `--status-interval 1` for periodic statistics. Logs are saved to `braindance.log` (overwritten each launch).

V18 adds playback controls, 30-frame buffers, smaller settings, SLAM reset and cloud-only object labels. Buffers are in RAM, not video files: 30 frames last about 1 second at 30 depth FPS, 3 seconds at 10 FPS, or 7.5 seconds at 4 SLAM map FPS. Increase buffer size or reduce update rate for longer replay. Dense clouds can consume hundreds of MB of RAM. Real model downloads, physical sensors, GPU acceleration and a clean installation must be verified on the target system.
