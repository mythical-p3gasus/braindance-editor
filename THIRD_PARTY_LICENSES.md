# Third-party licenses and model notices

**Braindance Editor** — dependency and model inventory, reviewed 6 December 2026.

Braindance Editor is an independent computer-vision application inspired by the Braindance interface in *Cyberpunk 2077*. It is not affiliated with or endorsed by CD PROJEKT RED. Third-party names are used for identification only; their respective owners retain their rights.

## Scope

This inventory covers the 12 depth-model options in `depth_models.py` and `onnx_depth.py`, the object detector in `vision.py`, the 12 direct Python requirements, and major optional native dependencies. It was prepared from the `Braindance_Editor.zip` source distribution and a check of the corresponding Debian package contents, with upstream license and model-card references below. Neither archive reviewed contains pretrained model weights, vendored model repositories, or installed Python dependency wheels. Models and packages are obtained separately during setup or use.

The license chosen for Braindance Editor's own source code does not grant rights to third-party software, checkpoints, training data, or trademarks. These components remain subject to their own terms. This document is a notice and review aid, not a substitute for the complete upstream licenses or a legal opinion. It does not select a license for Braindance Editor itself.

## 1. Depth estimation models

The option names below match the application. License status concerns the specified checkpoint or distribution, not merely the inference library.

| Application option | Upstream model/checkpoint | Published license or status | Commercial-use guidance |
|---|---|---|---|
| `depth-anything-v2-small` | [Depth-Anything-V2-Small-hf](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) | Apache-2.0 | Permitted under the published terms. |
| `depth-anything-v2-base` | [Depth-Anything-V2-Base-hf](https://huggingface.co/depth-anything/Depth-Anything-V2-Base-hf) | CC-BY-NC-4.0 | Non-commercial only unless separately authorized. |
| `depth-anything-v2-large` | [Depth-Anything-V2-Large-hf](https://huggingface.co/depth-anything/Depth-Anything-V2-Large-hf) | CC-BY-NC-4.0 | Non-commercial only unless separately authorized. |
| `depth-anything-v2-metric-indoor-small` | [Depth-Anything-V2-Metric-Indoor-Small-hf](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf) | Unconfirmed: no explicit license displayed on the reviewed model card | Obtain checkpoint-specific permission or clarification before commercial use or redistribution. Do not assume the relative Small model's Apache license automatically applies. |
| `depth-anything-v2-metric-indoor-large` | [Depth-Anything-V2-Metric-Indoor-Large-hf](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf) | Unconfirmed: no explicit license displayed on the reviewed model card; Large backbone has non-commercial terms | Do not assume commercial rights; seek clarification before use or redistribution. |
| `depth-anything-v2-metric-outdoor-large` | [Depth-Anything-V2-Metric-Outdoor-Large-hf](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf) | Model card displays Apache-2.0, but upstream Large backbone has CC-BY-NC-4.0 terms | Conflicting licensing evidence; obtain confirmation from the rights holder before commercial use or redistribution. |
| `depth-pro` | [Apple DepthPro-hf](https://huggingface.co/apple/DepthPro-hf) | Apple Machine Learning Research Model License (`apple-amlr`); model-card body also refers to Apple-ASCL | Research purposes only under the AMLR terms; not cleared for general commercial deployment. See below. |
| `midas-small` | [MiDaS v3_1 Hub release](https://github.com/isl-org/MiDaS/tree/v3_1), `MiDaS_small` / `midas_v21_small_256.pt` | MIT upstream project; separate checkpoint grant not independently verified | Permissive project code; verify the specific weights and any applicable terms before commercial redistribution. |
| `zipdepth` | [ZipDepth](https://github.com/fabiotosi92/ZipDepth), `checkpoints/zipdepth_base.pth` | MIT upstream repository, including published checkpoint directory; separate checkpoint terms not independently verified | Repository terms are permissive; confirm checkpoint coverage and provenance before commercial distribution. |
| `fastdepth` | [Axelera AI FastDepth ONNX](https://media.axelera.ai/artifacts/model_cards/weights/depth_estimation/fast_depth_224x224.onnx) | MIT, as reported for FastDepth in the [Axelera model zoo](https://docs.axelera.ai/sdk/reference/models/model-zoo/) | Permissive as listed; retain upstream notices and confirm artifact-specific terms if redistributing. |
| `fastdepth-int8` | Locally quantized FastDepth, produced by `prepare_fastdepth.py` | Subject to the source checkpoint's terms; standard input is the MIT-listed Axelera model above | Quantization does not eliminate original license obligations. Use calibration images you have rights to use. |
| `depth-anything-v2-small-onnx` | [ONNX Community quantized Depth Anything V2 Small](https://huggingface.co/onnx-community/depth-anything-v2-small/blob/main/onnx/model_quantized.onnx) | Apache-2.0 per [conversion model card](https://huggingface.co/onnx-community/depth-anything-v2-small/blob/main/README.md) and original Small model | Permitted under the published terms; retain original and conversion notices as applicable. |

### Model credits and special conditions

- **Depth Anything V2:** Lihe Yang and collaborators; [official repository and license explanation](https://github.com/DepthAnything/Depth-Anything-V2#license). The original relative Small and larger models use different licenses. The [metric-depth documentation](https://github.com/DepthAnything/Depth-Anything-V2/tree/main/metric_depth) and [upstream licensing question](https://github.com/DepthAnything/Depth-Anything-V2/issues/245) provide context for the unresolved metric checkpoint terms. For CC-BY-NC-4.0 models, follow the [full license](https://creativecommons.org/licenses/by-nc/4.0/legalcode), including attribution, non-commercial limitations and change notices when applicable. Do not present those models as OSI-licensed open-source components.
- **Depth Pro:** Apple and its research collaborators. The `apple/DepthPro-hf` repository metadata identifies AMLR, while older descriptive text refers to Apple-ASCL. Apply the restrictive research-model terms pending clarification of the discrepancy. See Apple's [research model license](https://huggingface.co/apple/DepthPro/blob/main/LICENSE) and [model card](https://huggingface.co/apple/DepthPro-hf/blob/main/README.md). If authorized to redistribute, reproduce the applicable agreement and the attribution required by its distribution clause; comply with restrictions on derivatives and other uses.
- **MiDaS:** Intel ISL and contributors; [source license](https://github.com/isl-org/MiDaS/blob/v3_1/LICENSE), [official release](https://github.com/isl-org/MiDaS/releases/tag/v3_1). The app loads the tagged Hub implementation and its weights at runtime. The project license alone is not a separate audit of the training datasets or released weight file.
- **ZipDepth:** Fabio Tosi, Luca Bartolomei, Matteo Poggi and Stefano Mattoccia; [official repository](https://github.com/fabiotosi92/ZipDepth). Its published MIT license is in the upstream repository. For commercial redistribution, verify that the specific checkpoint is covered and that any relevant upstream model or distillation terms have been addressed; no conclusion about separate teacher-model rights is made here.
- **FastDepth:** Diana Wofk and collaborators, MIT; [original implementation](https://github.com/dwofk/fast-depth). The actual ONNX file used by this application is distributed by Axelera AI, whose model zoo lists MIT. This application does not include Gather's weights or rendering code. The local quantization tool preserves the need to comply with source checkpoint terms.
- **Custom models:** `--onnx-model-path` and `--zipdepth-checkpoint` may load user-supplied files with different licenses. The user or distributor must verify the terms of the actual replacement artifact. The above status does not automatically extend to alternate models, revisions, or conversions.

## 2. Object detection

| Component | Source | License / status |
|---|---|---|
| SSDLite320 MobileNetV3 Large implementation | [Torchvision model documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.ssdlite320_mobilenet_v3_large.html) | Torchvision library: BSD-3-Clause. |
| SSDLite320 MobileNetV3 Large pretrained `DEFAULT` (`COCO_V1`) weights | [Torchvision source and weight definition](https://github.com/pytorch/vision/blob/main/torchvision/models/detection/ssdlite.py) | Separate checkpoint license not conclusively established in this review. Torchvision [warns about model-specific and dataset-derived conditions](https://docs.pytorch.org/vision/main/models.html). Do not infer an unrestricted weight license from the library's BSD license. Verify the particular weight release and any applicable [COCO terms](https://cocodataset.org/#termsofuse) before commercial use or redistribution. |

The application does not distribute the COCO dataset. The detector obtains pretrained weights through torchvision when enabled. The license of a dataset and the license of a trained model are distinct; dataset restrictions should not be mechanically assumed to apply to every model output.

## 3. Direct Python dependencies

The versions below are the ranges in `requirements.txt`, not a lockfile or a record of an installed environment. The table lists the primary project licenses; binary wheels may contain additional components and notices.

| Package / version requirement | Primary license | Upstream reference | Purpose |
|---|---|---|---|
| `numpy>=1.26,<3` | BSD-3-Clause | [NumPy license](https://github.com/numpy/numpy/blob/main/LICENSE.txt) | Numerical arrays, geometry |
| `opencv-python>=4.9,<5` | MIT packaging; Apache-2.0 OpenCV 4.x library | [Package license notes](https://pypi.org/project/opencv-python/), [OpenCV license](https://github.com/opencv/opencv/blob/4.x/LICENSE) | Video capture, feature tracking, stereo depth |
| `pygame>=2.5,<3` | LGPL-2.1 (check exact release terms) | [Pygame license](https://github.com/pygame/pygame/blob/main/docs/LGPL.txt) | Desktop UI and controls |
| `moderngl>=5.10,<6` | MIT | [ModernGL project](https://pypi.org/project/moderngl/) | GPU point rendering |
| `Pillow>=10` | MIT-CMU / historical HPND-style PIL license | [Pillow license](https://github.com/python-pillow/Pillow/blob/main/LICENSE) | Image handling |
| `torch>=2.7,<3` | BSD-3-Clause primary project license; additional third-party terms in wheels | [PyTorch license](https://github.com/pytorch/pytorch/blob/main/LICENSE) | Neural network inference |
| `torchvision>=0.22,<1` | BSD-3-Clause (library code) | [Torchvision license](https://github.com/pytorch/vision/blob/main/LICENSE) | Vision models and transforms |
| `transformers>=4.48,<5` | Apache-2.0 | [Transformers license](https://github.com/huggingface/transformers/blob/main/LICENSE) | Hugging Face depth-model integration |
| `timm==0.6.12` | Apache-2.0 | [Pinned release](https://pypi.org/project/timm/0.6.12/) | MiDaS model backbones |
| `onnxruntime>=1.20,<2` | MIT | [ONNX Runtime license](https://github.com/microsoft/onnxruntime/blob/main/LICENSE) | CPU ONNX inference and quantization |
| `onnx>=1.16,<2` | Apache-2.0 | [ONNX license](https://github.com/onnx/onnx/blob/main/LICENSE) | Model format and quantization |
| `open3d>=0.19,<0.21` | MIT | [Open3D license](https://github.com/isl-org/Open3D/blob/main/LICENSE) | TSDF volumetric fusion |

All these primary library licenses permit commercial use under their respective terms. This does **not** establish commercial permission for all pretrained weights or every bundled binary dependency.

## 4. Native libraries, hardware and indirect dependencies

| Component | License / notes |
|---|---|
| OpenKinect `libfreenect` / `libfreenect_sync` | Dual Apache-2.0 / GPL-2.0 license per the [OpenKinect repository](https://github.com/OpenKinect/libfreenect). Installed separately for Kinect v1. Choose an applicable license path when redistributing. |
| Python, Tk/Tcl | [Python PSF license and bundled notices](https://docs.python.org/3/license.html); [Tcl/Tk terms](https://www.tcl-lang.org/software/tcltk/license.html). Provided by the runtime or OS. |
| SDL, SDL_ttf, fonts and other Pygame dependencies | Separate component licenses; SDL2 uses [zlib](https://github.com/libsdl-org/SDL/blob/SDL2/LICENSE.txt). Preserve Pygame wheel notices, including any font and multimedia library terms. |
| OpenCV wheel libraries | Depending on platform and version, may include FFmpeg (LGPL), Qt (LGPL) and other codecs/libraries. See [wheel licensing notes](https://pypi.org/project/opencv-python/) and the exact distribution's third-party notices. |
| NumPy / Open3D / ONNX Runtime native libraries | May include BLAS, math, compiler runtime, graphics and other components under separate terms. Consult installed wheel license files. |
| ModernGL context and system graphics | Includes indirect packages such as glcontext, plus operating-system graphics drivers and implementations. See [glcontext](https://pypi.org/project/glcontext/) and the relevant driver's terms. |
| AMD ROCm | Separate component-specific licenses; see [ROCm source](https://github.com/ROCm/ROCm). Do not assume a single license covers all AMD runtime binaries and bundled dependencies. |
| NVIDIA CUDA / cuDNN | NVIDIA SDK terms and component-specific redistribution conditions may apply; see [CUDA EULA](https://docs.nvidia.com/cuda/eula/) and [NVIDIA licensing information](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-software-licensing-overview-and-faq/). PyTorch's BSD license does not replace those terms. |
| Debian/Ubuntu system dependencies | `python3`, `python3-venv`, `python3-tk`, `ca-certificates`, `libgl1`, `libegl1`, `libglib2.0-0` (or `-0t64`), `libgomp1`. These are declared dependencies rather than bundled copies. See the installed packages' `/usr/share/doc/<package>/copyright` and distro source packages. |

## 5. Distribution and compliance

- License Braindance Editor's own original code separately in `LICENSE`. Do not use that file to relicense third-party components.
- Keep this notice with source and binary releases. If redistributing third-party software or models, include their complete license texts, applicable copyright and attribution notices, and any required NOTICE files. This summary and its links alone may not satisfy distribution requirements.
- Follow LGPL obligations when distributing Pygame or other LGPL components, including applicable notices, source availability and the ability to replace or relink covered libraries as required by the specific license. If distributing modified LGPL/GPL components, comply with their corresponding-source obligations. Check license compatibility for the actual combination and distribution method.
- Do not bundle non-commercial, research-only, or unclear-license model checkpoints in a general-purpose commercial release without authorization. Downloading them separately does not waive their use restrictions. The existing source and Debian package expose these optional models but do not enforce commercial-use restrictions in the UI.
- For a commercial deployment, the relative Depth Anything V2 Small and its listed ONNX conversion are the clearest permissive model choices in this inventory. The standard FastDepth ONNX artifact is listed as MIT by its provider, subject to the artifact-specific check noted above. Disable or omit restricted and unconfirmed model options in commercial builds pending appropriate review. Review the detector independently.
- If licensing the application under GPL, do not assume that restricted model weights can be relicensed as GPL or bundled into a combined distribution without additional analysis. Keeping weights separately downloaded is useful packaging practice, not a guarantee of license compatibility.
- Preserve third-party credits and license texts when publishing modified code or redistributing model conversions. Do not imply sponsorship or endorsement by the game developer or model authors.

## 6. Before each release

The project uses version ranges and runtime downloads; a full transitive dependency and binary-license audit requires the actual environment and exact model revisions used for a release. In a clean release environment, after installing the intended CPU/CUDA/ROCm profile, generate an inventory:

```bash
python -m pip freeze > release-requirements.txt
python -m pip install pip-licenses
pip-licenses --with-authors --with-urls --format=markdown > dependency-license-inventory.md
```

Review the generated output against the original license files shipped with each installed distribution, including `.dist-info/licenses` where present. Record model URLs, immutable revisions and hashes; archive applicable notices; verify optional ZipDepth/MiDaS dependencies, training-data considerations, native and GPU libraries. Repeat for each platform and build profile. Do not mistake package metadata or the automated inventory for a complete legal review.

**Open items:** exact installed/transitive wheel inventory; checkpoint-specific rights for metric Depth Anything variants, SSDLite and the noted MiDaS/ZipDepth weights; actual model revisions and upstream notices; commercial-use and redistribution review for any bundled GPU runtime. No full legal clearance is claimed. If commercial deployment or redistribution is planned, seek clarification from relevant rights holders and qualified legal advice where necessary.
