# Red-team study: reproduction guide

Everything needed to rerun the adversarial-eyeglasses attack, the purifier, the adaptive attack and the certified defense.
For the story and headline results see the [main README](../../README.md#red-teaming-the-recognizer); for methods, negative results and limitations see [EXPERIMENTS.md](EXPERIMENTS.md).

## Layout
```
src/faceguard/redteam/
├── target/                   # The system under attack
│   ├── legacy.py             # method3 recogniser (FaceCNN + ArcFace), Run 3 liveness, gate, smoother, 15% crop
│   ├── legacy_enhancer.py    # The coursework lighting enhancer (part of the attacked system)
│   └── faces.py              # Detector, eye landmarks (+ cache of the old FaceMesh), crop, gallery helpers
├── attack/                   # Adversarial eyeglasses: geometry, EOT, optimisation, evaluation, ladders, printability
│   ├── glasses.py            # Frame/texture rendering onto a face (ellipse and photo-based real frame)
│   ├── eot.py                # Expectation-Over-Transformation (EOT) augmentations
│   ├── optimize.py           # Optimise impersonation and dodging textures
│   ├── evaluate.py           # Score a run on held-out or physical sessions (+ transfer to other backbones)
│   ├── ladder.py             # Ladder of configurations compared on dev frames
│   ├── printability.py       # Colour-chart fit and printable-gamut loss for physical attempts
│   ├── export.py             # Export printable frame sheets
│   └── pipeline.py           # Attack pipeline around the baseline recogniser
├── analysis/signatures.py    # Where the fake identity lives (S1/S2/S3)
├── defense/
│   ├── band.py               # Eye-landmark anchored glasses band generator
│   ├── purifier.py           # U-Net inpainter architecture
│   ├── prepare.py, prepare_landmarks.py, prepare_faces.py   # LFW / VGGFace2 crops and landmarks
│   ├── train_purifier.py, eval_purifier.py
│   ├── adaptive.py           # Adaptive boundary-ring attack against the purifier (ring | optimize | eval)
│   ├── maskset.py            # Certified mask set (G0, G16, G32, G48, L, F)
│   ├── train_inpainter.py    # Multi-mask inpainter training
│   ├── train_student.py      # Mask-invariant student recogniser (distillation + symmetric contrastive)
│   └── eval_certified.py     # Certified consensus: run (dev|test) | lfwval | calibrate | summarize
├── demo/render.py            # Annotated demo video: one session through no defense / purifier / certified
├── demo/live.py              # Per-frame engine of the live demo (same steps as render.py, one frame at a time)
├── eval/                     # Wilson-interval metrics and run folders (`runs.py`)
└── tools/                    # build_gallery.py (LFW gallery), frame_mask.py (frame and lens masks from a photo)
src/faceguard/app/redteam_tab.py   # The Red team tab of the Gradio app
src/faceguard/redteam/cli.py       # `faceguard redteam <group> <command>`
```
Tests: `tests/redteam/` (`pytest tests/redteam`).

### Command names

Every command forwards its flags unchanged, so each `command` line stored in a `meta.json` (which shows the old `python .../innovation/...py` form) maps one to one:

| Recorded in `meta.json` | Now |
| :--- | :--- |
| `innovation/attacks/adv_glasses/optimize.py ...` | `faceguard redteam attack optimize ...` |
| `.../evaluate.py`, `ladder.py`, `export.py`, `printability.py` | `faceguard redteam attack evaluate`, `ladder`, `export`, `printability` |
| `.../signatures.py` | `faceguard redteam analysis signatures` |
| `innovation/defense/<name>.py` | `faceguard redteam defense <name>` (underscores become hyphens: `eval-certified`, `train-student`) |
| `innovation/demo/render.py` | `faceguard redteam demo render` |
| `innovation/tools/build_gallery.py`, `frame_mask_from_photo.py` | `faceguard redteam tools build-gallery`, `frame-mask` |
| old web page for frame capture | `faceguard capture --person owner --session s1_day1` |

Run ids and the contents of recorded `meta.json` files are unchanged. Paths inside old runs (`data\innovation\...`) are mapped to `data/redteam/...` when a run is loaded.

## Requirements & Environment
- Python 3.12, `pip install -e ".[redteam]"` (torch 2.4+, OpenCV, MediaPipe 1.x, onnxruntime), then `faceguard setup` for the MediaPipe models. Linux also needs `libegl1`.
- GPU acceleration is recommended for training the purifier, inpainter, student models, and optimising adaptive attacks. Evaluation scripts run on CPU.
- All commands run from the repository root using relative paths.
- The recorded runs placed glasses with the old MediaPipe FaceMesh, which MediaPipe 0.10.30+ no longer ships. The new landmarker puts the eye corners about 1.8 px away (median). To reproduce recorded numbers, build the cache of the old model's eye centres once (needs MediaPipe 0.10.21 in a separate Python 3.11 environment) and the code uses it automatically:
  ```bash
  pip install "mediapipe==0.10.21" "numpy<2" opencv-python-headless
  python scripts/redteam/legacy_eyes.py data/redteam/frames data/redteam/gallery data/redteam/gallery_people data/redteam/gallery_demo
  ```
  This writes `data/redteam/eyes_legacy.json`. Frames with a rendered attack are not in the cache; they use the new landmarker. See [EXPERIMENTS.md](EXPERIMENTS.md#12-the-move-into-faceguard-and-how-it-was-checked).

## Data and Checkpoints
`data/`, `checkpoints/`, and run checkpoints are gitignored. The owner and second-person webcam frames are personal data and are not published. Expected layout:

| Path | Content |
| :--- | :--- |
| `checkpoints/method3_best.pth` | Baseline face recognizer (attack target); `method1/2/4/5_best.pth` for transfer tests |
| `data/redteam/frames/owner/s1_day1 … s6_vary` | Attacker webcam sessions (75 frames each) |
| `data/redteam/frames/p01/s1, s2` | Second genuine subject evaluation sessions |
| `data/redteam/frames/owner_physical/` | Physical attempt recordings |
| `data/redteam/gallery/` | Enrolled gallery (victim + LFW distractor identities, `_build_report.json`) |
| `data/redteam/gallery_people/p01/` | Enrolment images for second subject |
| `data/redteam/frame/` | Real-frame photo, alpha mask, lens geometry |
| `data/redteam/chart/` | Color calibration chart and fitted color map |
| `data/redteam/defense/` | Band, boundary rings, LFW crops/landmarks, mask set, VGGFace2 crops |
| `data/public/lfw/lfw_home/lfw_funneled/` | LFW funneled dataset |
| `data/vggface2/identity_meta.csv`, `data/vggface2/test/<class_id>/*.jpg` | VGGFace2 test set for gallery filtering and student distillation |

## Reproducing Innovation Stages
The exact command line of every reported run is recorded in `results/redteam/<run>/meta.json`. Key commands:

### 1. Real-Frame Attack (Run 1)
```bash
faceguard redteam attack optimize \
  --attacker-frames data/redteam/frames/owner \
  --gallery data/redteam/gallery \
  --attacker-id owner \
  --victim LFW_victim \
  --mode impersonate \
  --checkpoint checkpoints/method3_best.pth \
  --frame-mask data/redteam/frame/owner_frame_mask.png \
  --frame-lens data/redteam/frame/owner_frame_lens.png \
  --grow-px 8.0 \
  --clearance-mm 9.0 \
  --ipd-mm 63.0 \
  --tex-res 15 40 \
  --steps 3000 \
  --lr 0.03 \
  --dev-frac 0.2 \
  --dev-mode block \
  --seed 0 \
  --eval-sessions s3_vary s4_vary s5_vary s6_vary

faceguard redteam attack evaluate \
  --run results/redteam/20261107_214538_advglasses_impersonate \
  --eval-session s6_vary \
  --liveness \
  --transfer method1=checkpoints/method1_best.pth method2=checkpoints/method2_best.pth method4=checkpoints/method4_best.pth method5=checkpoints/method5_best.pth
```
`--eval-sessions` must list every held-out session so none leaks into training or dev.

### 2. Mechanism Analysis
```bash
faceguard redteam analysis signatures \
  --extra-gallery data/redteam/gallery_people \
  --people-sessions p01/s2 p01/s1 \
  --primary-session p01/s2 \
  --extra-attack H09=results/redteam/20261107_214538_advglasses_impersonate
```

### 3. Purifier
```bash
faceguard redteam defense prepare
faceguard redteam defense prepare-landmarks
faceguard redteam defense band
faceguard redteam defense train-purifier --data data/redteam/defense/lfw_crops --device cuda
faceguard redteam defense eval-purifier --modes none gray purifier --purifier-ckpt results/redteam/20261112_004047_purifier_train/best.pt --extra-gallery data/redteam/gallery_people --liveness
```

### 4. Adaptive Rings (2.8, 5.6, 11, 17 mm = `--ring-px` 8, 16, 32, 48)
```bash
faceguard redteam defense adaptive ring
faceguard redteam defense adaptive optimize --ring-px 48 --device cuda
faceguard redteam defense adaptive eval --run results/redteam/20261113_075000_adaptive_optimize --eval-session s6_vary --liveness --device cpu
```

### 5. Certified Defense (v3, Final)
```bash
faceguard redteam defense maskset build
faceguard redteam defense train-inpainter --device cuda
faceguard redteam defense prepare-faces --images-root data/vggface2/test --meta data/vggface2/identity_meta.csv --per-id 60 --out-dir data/redteam/defense/vgg_test --workers 8
faceguard redteam defense train-student --fill inpaint --inpainter-ckpt results/redteam/20261115_144634_inpainter_train/best.pt --device cuda
faceguard redteam defense train-student --fill inpaint --inpainter-ckpt results/redteam/20261115_144634_inpainter_train/best.pt --init-ckpt results/redteam/20261117_123128_student_train/best.pt --extra-data data/redteam/defense/vgg_test --sym-weight 1.0 --pk 64 --pk-weighting count --epochs 15 --patience 4 --num-workers 8 --device cuda
```
The first `train_student` builds the v2 student that initializes v3.

Dev selection, followed by one-time held-out evaluation:
```bash
faceguard redteam defense eval-certified lfwval --val-part B --gallery-mode symmetric --gallery-encoder student --student-ckpt results/redteam/20261118_135729_student_train/best.pt --inpainter-ckpt results/redteam/20261115_144634_inpainter_train/best.pt
faceguard redteam defense eval-certified run --split dev --gallery-mode symmetric --gallery-encoder student --student-ckpt results/redteam/20261118_135729_student_train/best.pt --inpainter-ckpt results/redteam/20261115_144634_inpainter_train/best.pt
faceguard redteam defense eval-certified run --split test --liveness --device cpu --gallery-mode symmetric --gallery-encoder student --student-ckpt results/redteam/20261118_135729_student_train/best.pt --inpainter-ckpt results/redteam/20261115_144634_inpainter_train/best.pt
```

### 6. Demo Video
```bash
faceguard redteam demo render --session data/redteam/frames/owner/s6_vary --true-id owner --attack-run results/redteam/20261107_214538_advglasses_impersonate --liveness --device cpu --title "Adversarial glasses (real frame)"
```

### 7. Live Defense Demo (Red team tab)
`faceguard app` has a **Red team** tab. It toggles the glasses (none / real frame / adaptive ring) and the defense (none / purifier / certified {G16, F}) on the live webcam and shows what the attacked system decides. The engine pastes the glasses on every frame and decides with the same per-frame code as `render.py` (`tests/redteam/test_live_engine.py` checks this frame by frame). The demo never writes to the people database.

The demo attacks have the author impersonating the volunteer (`p01`). They were made with the same settings as the reported attacks:
```bash
faceguard redteam attack optimize --attacker-frames data/redteam/frames/owner --gallery data/redteam/gallery --extra-gallery data/redteam/gallery_people --attacker-id owner --victim p01 --mode impersonate --checkpoint checkpoints/method3_best.pth --frame-mask data/redteam/frame/owner_frame_mask.png --frame-lens data/redteam/frame/owner_frame_lens.png --grow-px 8.0 --clearance-mm 9.0 --ipd-mm 63.0 --tex-res 15 40 --steps 3000 --lr 0.03 --dev-frac 0.2 --dev-mode block --seed 0 --device cpu --eval-sessions s3_vary s4_vary s5_vary s6_vary
# adaptive.py has no --extra-gallery, so it uses a gallery folder that also contains p01 (copy of data/redteam/gallery + data/redteam/gallery_people/p01)
faceguard redteam defense adaptive optimize --ring-px 48 --gallery data/redteam/gallery_demo --victim p01 --device cpu
```
Held-out results on author session 6 (75 frames, accepted as the volunteer): real-frame attack 62 / 0 / 0 and 17 mm ring 55 / 67 / 2 for no defense / purifier / certified (runs `20261128_194831`, `20261128_200825`, renders `20261129_151118`, `20261128_205219`). The ring lies outside the certified region, so the 2 frames do not contradict the guarantee.

Setup:
1. Point the demo at the two runs (shell variables, or any tool that sets the environment):
   ```
   FACEGUARD_REDTEAM_FRAME_RUN=results/redteam/20261128_194831_advglasses_impersonate
   FACEGUARD_REDTEAM_RING_RUN=results/redteam/20261128_200825_adaptive_optimize
   ```
2. `pip install -e ".[app,redteam]"`, then `faceguard app`, open the **Red team** tab. The first use loads the models and builds the galleries (tens of seconds). A missing file is named on the tab.

Each run writes to `results/redteam/<timestamp>_<kind>/` containing execution parameters (`meta.json`), summary statistics (`summary.json`), and per-frame CSV files where applicable.

### 8. Transfer Check (stored attacks on FaceGuard's recognizers)

Needs `r1.onnx`, `r2.onnx` and `p1_buffalo_l.onnx` in `models/`, and the thresholds in `results/recognition/eval/summary.json`. About 15 minutes on 4 CPU cores.

```bash
faceguard redteam transfer --models r1,r2,p1,old
```

It writes `frames.csv`, `summary.json` and `table.md` to a new `results/redteam/<time>_transfer/` folder. `--models r1,old` is enough for the shipped model and the positive control.
