# Face Anti-Spoofing (Liveness Detection)

Detects presentation attacks (printed photos, photos or videos on a phone screen) for the attendance system.
The model is trained on **CelebA-Spoof** (Hugging Face copy) with $80 \times 80$ input and a binary output: `live` (Real) vs `spoof` (Fake).

## Structure

| File | Role |
| :--- | :--- |
| `liveness_detector.py` | `LivenessDetector`: MediaPipe face detection → calibrated crop → model → `p_live` |
| `fas_model.py` | Architectures: `MultiFTNet` (MiniFASNetV2SE + Fourier branch `FTGenerator`) and `MobileNetV3FAS`; `build_model(config["model"])` |
| `fas_common.py` | Single source of preprocessing (resize, normalize), bbox crop, Fourier target, reading/validating `liveness_config.json` |
| `temporal.py` | `LivenessSmoother`: temporal smoothing + hysteresis; `make_smoother(config)` |
| `gates.py` | `face_size_status`: distance gate on face width / frame width |
| `phone_detector.py` | `face_in_phone` + `PhoneDetector` (YOLOv8, offline evaluation only) |
| `tools/` | Data preparation, capture, evaluation and demo scripts (see section 4) |

Tests: `tests/liveness/`. Evaluation results: `results/liveness/`.

---

## 1. Supported architectures

`LivenessDetector` reads `model.arch` in `liveness_config.json` to build the right architecture, then loads the weights:

1. **`MultiFTNet/MiniFASNetV2SE` (Run 2, from scratch):** trained from scratch, no pretrained weights.
   ```json
   "model": {"arch": "MultiFTNet/MiniFASNetV2SE", "num_classes": 2, "embedding_size": 128, "conv6_kernel": [5, 5]}
   ```
2. **`MobileNetV3Large-FT` (Run 3, fine-tune):** transfer learning on a MobileNetV3-Large backbone (ImageNet) with the auxiliary Fourier branch (`FTGenerator`, 40 channels at the stride-8 feature map).
   ```json
   "model": {"arch": "MobileNetV3Large-FT", "num_classes": 2, "pretrained_init": "torchvision IMAGENET1K_V1"}
   ```

Both use the loss $\mathcal{L}_{\text{CE}} + \mathcal{L}_{\text{FT}}$; the threshold is chosen on the validation set by minimizing ACER ($\text{ACER} = \frac{\text{APCER} + \text{BPCER}}{2}$).

---

## 2. Checkpoints & configuration

`checkpoints/` is gitignored, so `.pth`/`.json` files are shared manually. By default the detector reads:
- `checkpoints/liveness_best.pth`
- `checkpoints/liveness_config.json`

To switch between Run 2 and Run 3, put the matching pair of files in `checkpoints/` (or point to them with environment variables, see section 3).

| Location | Model | Used for |
| :--- | :--- | :--- |
| `checkpoints/liveness_best.pth` + `liveness_config.json` | **Run 3** (`MobileNetV3Large-FT`), with `smoothing` + `gate` | **Demo / system** (default) |
| `checkpoints/liveness_run3/` | Run 3 (original, same config as root) | Reference |
| `checkpoints/liveness_run2/` | Run 2 (from scratch), threshold chosen on val (0.8141) | Original for the report |
| `checkpoints/liveness_run2_live/` | Run 2, live-calibrated threshold 0.10 | Report (from scratch) + baseline for `tools/offline_eval.py` |

Example `liveness_config.json`:
```json
{
  "input_size": 80,
  "ft_size": 10,
  "class_names": ["live", "spoof"],
  "live_index": 0,
  "normalize": {"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5], "color": "RGB"},
  "crop": {"scale_w": 1.6, "scale_h": 1.6, "shift_x": 0.0, "shift_y": 0.0},
  "threshold": 0.50,
  "model": {"arch": "MultiFTNet/MiniFASNetV2SE", "num_classes": 2, "embedding_size": 128, "conv6_kernel": [5, 5]},
  "smoothing": {"enabled": true, "window_s": 1.5, "t_on": 0.20, "t_off": 0.05, "min_frames": 3, "reset_s": 1.0, "jump_ratio": 0.5},
  "gate": {"enabled": true, "min_ratio": 0.22, "max_ratio": 0.70}
}
```
Required keys: `input_size`, `ft_size`, `class_names`, `live_index`, `crop`, `threshold`, `model`. `smoothing` and `gate` are optional.

### 2.1 Temporal smoothing + distance gate

When the config has `smoothing.enabled = true`, the backend (`backend/main.py`) creates one `LivenessSmoother` per WebSocket connection and decides on the smoothed state instead of each frame:

- Averages `p_live` over a `window_s`-second window; switches to `Real` when the average is ≥ `t_on` and to `Fake` when it is < `t_off` (hysteresis).
- The state resets when the face is missing for more than `reset_s` seconds or the bbox center jumps by more than `jump_ratio` × the previous face width.
- Returned labels: `Real`, `Fake`, `Checking` (fewer than `min_frames`), `Move closer` / `Move back` (face width outside [`min_ratio`, `max_ratio`] × frame width).
- Emotion / recognition run only when the state is `Real`. `liveness.score` = smoothed average; `liveness.raw_score` = score of the current frame.
- A config without the `smoothing` key (e.g. Run 2) → per-frame decisions as before.

---

## 3. Environment variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `LIVENESS_CHECKPOINT` | `checkpoints/liveness_best.pth` | Path to the `.pth` weights |
| `LIVENESS_CONFIG` | `liveness_config.json` in the checkpoint's folder | Path to the config file |
| `LIVENESS_THRESHOLD` | `threshold` in the config | Overrides the Real/Fake threshold ($[0, 1]$) |

---

## 4. Tools

Run from the repo root (default paths such as `results/`, `data/`, `checkpoints/` are relative to the root). Extra tool dependencies are in `requirements-dev.txt`.

| Command | Purpose |
| :--- | :--- |
| `python -m liveness.tools.demo_photo [--save] [--img path]` | Liveness + emotion on still images in `liveness/tools/samples/` |
| `python -m liveness.tools.demo_webcam [--cam 0] [--threshold 0.45]` | Real-time liveness + emotion on the webcam (Q/ESC quits, S saves a frame) |
| `python -m liveness.tools.prepare_fas_data --out-dir ~/fas_data --n-train-shards 12` | Downloads CelebA-Spoof from Hugging Face, calibrates the MediaPipe crop, writes `train/val/test.npz` + `meta.json` |
| `python -m liveness.tools.capture --person <id>` | Records webcam data in 5 scenarios (real still/motion, spoof photo close/far, spoof video) into `data/liveness_capture/` |
| `python -m liveness.tools.live_eval [--checkpoint X.pth]` | Threshold calibration + live evaluation, 20 real / 20 spoof trials → `results/liveness/live/` |
| `python -m liveness.tools.offline_eval --sessions data/liveness_capture --models run3=checkpoints/liveness_best.pth` | Offline evaluation of smoothing/gate policies on captured data → `results/liveness/offline/` |
| `python -m liveness.tools.fft_probe` | High-frequency / moiré analysis (2D FFT) on the offline eval `frames.csv` |

---

## 5. Tests

```bash
python -m pytest tests/liveness
```
The tests use mocks and need no checkpoint or webcam.
