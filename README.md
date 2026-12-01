# ForensicsApp — Desktop Computer Vision & Digital Forensics Workstation

**ForensicsApp** is a native desktop workstation for inspecting, enhancing and analysing digital images. It runs everything from pixel-level inspection and classical filtering to keypoint matching, eigenfaces, bag-of-visual-words, CNN/YOLO/U-Net inference and CLIP zero-shot classification, all in one dark **Precision Forensic Darkroom** UI.

It has **37 tools across 7 domains**. Edits are undoable and every step is recorded in a labeled audit trail. Heavy models run in the background, and every trained model ships with a machine-readable **Model Passport** that records how it was trained and how well it performs.

```text
Python 3.10–3.12 · Tkinter/ttk · Pillow · NumPy · OpenCV · scikit-image · scikit-learn
TensorFlow/Keras · PyTorch · Ultralytics YOLO · Hugging Face Transformers · UMAP
```

---

## Key capabilities

### Interactive forensic viewport
- **Zoom from 10% to 1600%** (`clamp_zoom` in [`ui/image_view.py`](forensics_app/ui/image_view.py)). From 2× upward the viewport switches to **nearest-neighbour resampling**, so individual pixels stay sharp.
- Pan, fit-to-window, 1:1, and double-click zoom toggle.
- **Live `(x, y)` + pixel telemetry** under the cursor, reported as `RGB(...)`, `RGBA(...)` or `L(...)` depending on the image mode.
- **Before/After comparison**: a draggable **Split** view, an **Original** mode, and **Spacebar-peek** to flash the original while you hold the key.
- **On-canvas colour legend pills** for overlays such as detection classes and ground truth vs prediction.
- **Clickable empty state** with quick actions to open an image.

### Non-destructive *Analysis Output* viewport
A second viewport tab ([`ui/analysis_view.py`](forensics_app/ui/analysis_view.py)) collects every chart, match comparison, eigenface/codebook gallery and t-SNE/UMAP projection **without touching the working image**. Artifacts can be browsed, exported with **Save PNG…**, and optionally applied to the working image with **Promote to Working Image**, which is itself undoable.

### Collapsible, searchable 7-domain tool sidebar
- Accordion sections for the 7 canonical domains ([`ui/tool_sidebar.py`](forensics_app/ui/tool_sidebar.py)).
- **`Cmd+K` / `Ctrl+K`** focuses live search. Search matches tool titles, descriptions, IDs, keywords and domain names.
- **Capability badges** (`transform`, `overlay`, `artifact`, `analysis`) and **hover tooltips** ([`ui/tooltips.py`](forensics_app/ui/tooltips.py)).
- Tools that need an image are disabled until one is loaded.

### Structured results, history & evidence inspector
[`ui/inspector.py`](forensics_app/ui/inspector.py) provides:
- **KPI summary cards** and **horizontal confidence bars** for class scores.
- A details table with **Copy Value**, **Copy Key: Value** and **Export JSON…**.
- A **clickable undo/redo audit trail**. Every state is labeled with the tool that produced it, and clicking a state jumps straight to it.
- A **Model Passport viewer** ([`ui/passport_viewer.py`](forensics_app/ui/passport_viewer.py)) with KPIs plus **Accuracy / Loss training curves** read from the passport.

### Non-blocking execution and model caching
- **`TaskRunner`** ([`ui/task_runner.py`](forensics_app/ui/task_runner.py)) runs `execute()` for heavy tools on a worker thread and streams progress back to the status bar. Parameter dialogs (`collect_params`) always stay on the UI thread.
- **`ModelCache`** ([`core/model_cache.py`](forensics_app/core/model_cache.py)) is a thread-safe, session-wide cache. YuNet, YOLO, CLIP and the CNNs load once per session.

---

## The 37-tool suite

| Domain | Tools (`tool_id`) |
|---|---|
| **Inspection & Color** | Inspect image (`image_info`) · Convert to grayscale (`grayscale`) · Channel split (`channel_split`) · Channel swap (`channel_swap`) · Threshold masking (`masking`) · Image histogram (`histogram_visualization`) |
| **Tone & Contrast** | Contrast stretching (`contrast_stretching`) · Histogram equalization (`histogram_equalization`) · Adaptive contrast — CLAHE (`clahe`) · Histogram matching (`histogram_matching`) |
| **Filtering & Edges** | Gaussian blur (`gaussian_blur`) · Median filter (`median_filter`) · Sobel gradient (`sobel_filter`) · Unsharp mask (`image_sharpening`) · Box blur convolution (`convolution`) · Canny edges (`canny_edge_detection`) · Canny edge overlay (`canny_edge_visualization`) |
| **Features & Matching** | HOG descriptor visualization (`hog_extraction_visualization`) · HOG sliding-window search (`hog_detection`) · Normalized cross-correlation (`normalized_cross_correlation`) · Template matching (`template_matching`) · Corner detection — FAST / Harris (`corner_detection`) · Keypoint descriptors — ORB / SIFT (`descriptor_extraction`) · Image feature matching (`feature_matching`) · Folder image search — RANSAC (`folder_feature_matching`) |
| **Faces & Biometrics** | Face detection — YuNet, image or live webcam (`face_detection`) · Eigenface builder — PCA (`eigenfaces`) · Face recognition — Eigenfaces (`face_recognition`) |
| **Bag of Visual Words** | Codebook construction (`codebook_construction`) · Histogram of visual words (`word_histogram`) · BoVW classification — SVM (`bovw_classification`) |
| **Deep Learning & Vision-Language** | CNN image classification (`model_classification`) · YOLO object detection (`ultralytics_detection`) · Blood cell detection — YOLO vs GT (`blood_cell_detection`) · Food segmentation — U-Net vs GT (`food_segmentation`) · Embedding projection — t-SNE / UMAP (`feature_projection`) · CLIP zero-shot classification (`clip_zero_shot`) |

Each tool returns a `ToolResult`, and its `output_kind` decides where the output goes:
- `transform` and `overlay` results become a new **undoable** working-image state.
- `artifact` results go to *Analysis Output*.
- `analysis` results appear only in the Inspector.

---

## Models & artifacts

### Committed in [`models/`](models)

| Model | Files | Task | Training summary (from its passport) |
|---|---|---|---|
| **CIFAR-10 VGG-BN-GAP CNN** (application default) | `cifar10_vgg_bn_gap_v1.weights.h5`, `.keras`, `_passport.json` | 10-class image classification (32×32 RGB) | AdamW, augmentation + dropout + weight decay; 82 epochs (best epoch 67). **Test accuracy 87.45%**, best val accuracy 88.24%. Full Accuracy/Loss curves in the passport |
| **Blood Cells YOLO11n** | `blood_cells_yolo11n.pt`, `_passport.json` | Detection of `PC`, `RBC`, `WBC` (640×640) | YOLO11n trained from scratch for 50 epochs on Roboflow *blood-cell-st9na* v1 (CC BY 4.0) |
| **TrayDataset U-Net** (TorchScript) | `unet_tray_traced.pt` (+ `unet_tray.pth` state dict), `_passport.json` | Binary food / not-food segmentation (128×208) | Trained from scratch for 15 epochs with BCE + soft-Dice loss. **Val Dice 0.959**, test Dice 0.926 ± 0.059 |
| **Cached CIFAR-10 features** | `cifar10_test_features.npz` | Embeddings for `feature_projection` | 128-d VGG-BN-GAP embeddings of all 10,000 CIFAR-10 test images, so t-SNE/UMAP projections start instantly |

`cifar10_inceptionv3_transfer_v1_passport.json` documents an InceptionV3 ImageNet→CIFAR-10 transfer-learning experiment (75.2% test accuracy on a 500-image subset). Its weights are not committed.

### Downloaded on first use

| Model | Used by | Source |
|---|---|---|
| **YuNet** face detector (`face_detection_yunet_2023mar.onnx`) | `face_detection` | OpenCV Zoo, cached in `~/.cache/forensics_app/` |
| **YOLO11n COCO** (also `yolo11s` / `yolo11m`) | `ultralytics_detection` | Ultralytics hub (downloaded automatically) |
| **CLIP ViT-B/32** (`openai/clip-vit-base-patch32`) | `clip_zero_shot` | Hugging Face Hub. Runs on CUDA / Apple MPS / CPU |

### Training notebooks ([`notebooks/`](notebooks))
`train_cifar10_cnn.ipynb` · `train_cifar10_inceptionv3_transfer.ipynb` · `train_yolo_blood_cells.ipynb` · `unet_tray_food_segmentation.ipynb`. Each notebook writes the model passport that the app reads.

---

## Architecture

```mermaid
flowchart LR
    run["run.py / python -m forensics_app"] --> app["app.py: main()"]
    app --> MW["ui.MainWindow"]
    app --> REG["tools.build_tool_registry()"]
    subgraph UI["forensics_app/ui"]
        MW --> SB["ToolSidebar"]
        MW --> IV["ImageView"]
        MW --> AV["AnalysisView"]
        MW --> INS["Inspector + PassportViewer"]
        MW --> TR["TaskRunner"]
    end
    subgraph TOOLS["forensics_app/tools"]
        REG --> T["37 ForensicsTool subclasses"]
        T --> RES["ToolResult / ResultArtifact / LegendItem"]
    end
    subgraph CORE["forensics_app/core"]
        DOC["ImageDocument / DocumentSnapshot"]
        MC["ModelCache"]
        FMT["formats"]
    end
    MW --> DOC
    TR -- "execute(snapshot) on worker thread" --> T
    T --> MC
    T --> DOC
```

| Package | Responsibility |
|---|---|
| [`forensics_app/core`](forensics_app/core) | UI-independent state. `ImageDocument` holds the labeled, bounded undo/redo history; `DocumentSnapshot` is the immutable copy handed to worker threads; `ModelCache` is the thread-safe model cache; `formats` lists supported file types. **Imports no Tkinter, `ui` or `tools` code.** |
| [`forensics_app/tools`](forensics_app/tools) | The `ForensicsTool` contract ([`base.py`](forensics_app/tools/base.py)), the ordered `ToolRegistry` with search ([`registry.py`](forensics_app/tools/registry.py)), the canonical `TOOL_DOMAINS` and the 37 tool implementations. Sync tools implement `run()`. Async tools set `supports_async = True` and split work into `collect_params()` (UI thread) and `execute()` (worker thread, no dialogs). |
| [`forensics_app/ui`](forensics_app/ui) | `MainWindow` shell, `ImageView`, `AnalysisView`, `ToolSidebar`, `Inspector`, `PassportViewer`, `TaskRunner`, `ToolFormDialog`, hover tooltips and the dark ttk theme. |
| [`tests`](tests) | `unittest` suites for the document model, viewport math, UI shell, every tool family and cross-package architecture invariants. |

### Enforced invariants
[`tests/test_architecture.py`](tests/test_architecture.py) checks these automatically:
- The registry holds **exactly the 37 expected `tool_id`s**. Each has a title, a description and a category from the 7 canonical domains, and no legacy categories remain.
- Every `supports_async` tool overrides `execute()`, and an **AST scan** confirms that no `execute()` body touches `messagebox` or `Toplevel`.
- **Layer isolation**, via an AST scan of every module: `core/` never imports `tkinter`, `forensics_app.ui` or `forensics_app.tools`, and `tools/` never imports `forensics_app.ui.main_window`.
- All `models/*_passport.json` files parse, and weight, detector and segmenter discovery finds the committed models.
- A full `MainWindow` smoke test with the real registry: open an image, run a transform and an artifact tool, then undo, redo, jump through history and close cleanly.

---

## Quick start

Requires **Python 3.10–3.12**. This upper bound comes from TensorFlow 2.16+ and umap-learn.

```bash
python3.12 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

python run.py                        # or: python -m forensics_app
```

On some Linux distributions Tkinter is packaged separately, for example `sudo apt install python3-tk` on Ubuntu/Debian.

### Testing

```bash
python -m unittest discover -s tests -v
python -m compileall forensics_app
```

Tk-dependent tests skip automatically when no display is available.

### Adding a tool

1. Subclass `ForensicsTool`. Set `tool_id`, `title`, `description`, a `category` from `TOOL_DOMAINS`, and `tool_kind`.
2. Implement `run()`, or for heavy work set `supports_async = True` and implement `collect_params()` and `execute()`.
3. Register it in `build_tool_registry()` in [`forensics_app/tools/__init__.py`](forensics_app/tools/__init__.py), then update the expected IDs in `tests/test_architecture.py`.

---

## Origin & attribution

ForensicsApp started as the semester project shell for an **MSc Computer Vision** course, where each tool family followed the syllabus: filtering and edges, HOG, SIFT, bag of visual words, faces, CNNs, detection, segmentation and vision-language models. It has since been rebuilt into a portfolio-grade desktop product with a unified UI, a strict layered architecture, background execution, model passports and automated invariant tests. The original course handout is kept in [`docs/STUDENT_GUIDE.md`](docs/STUDENT_GUIDE.md).

Third-party models and datasets keep their own licences: Roboflow *blood-cell-st9na* (CC BY 4.0), Kaggle TrayDataset, OpenCV Zoo YuNet, Ultralytics YOLO11, and OpenAI CLIP via Hugging Face.
