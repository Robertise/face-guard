# Training the models

How R1, R2, the emotion model and the lighting model were trained, and how to do it again on one
rented GPU. Nothing here is needed to run the app.

There are two ways. `scripts/train/vast.sh` has every step as a shell command. The notebook
`scripts/train/vast_training.ipynb` covers the two longest ones (R2 and emotion) with progress
output and automatic resume, for a rented machine that offers Jupyter.

## What gets trained

| Id | Network | Loss | File it produces |
| --- | --- | --- | --- |
| R1 | MobileFaceNet-style CNN, 1.2 M parameters | ArcFace | `models/r1.onnx` |
| R2 | IResNet-50, 43.6 M parameters | AdaFace | `models/r2.onnx` |
| ablation | IResNet-50 | ArcFace | config ready, **not run yet** |

What came out (scores in [MODEL_CARDS.md](MODEL_CARDS.md), logs in `results/recognition/`):

| Run | Length | Time on one GPU | Best epoch | LFW / CFP-FP / AgeDB-30 |
| --- | --- | --- | --- | --- |
| R1 | 40 epochs | 2 h 15 min | 38 | 99.17 / 93.63 / 92.50 |
| R2 | 30 epochs | 6 h 25 min | 25 | 99.28 / 96.43 / 93.58 |
| Emotion | best epoch on the validation photos | minutes | – | 84.0% on the FER+ test photos |

Training photos: CASIA-WebFace, 10.6 K people and 491 K photos, already aligned to 112 x 112.
Scores are measured on LFW, CFP-FP and AgeDB-30. The pretrained P1 and P2 are reference points only
and are never shipped (their licences exclude commercial use).

## Before you rent anything

1. Push your branch so the instance can clone it, or upload a zip of the repository with `scp`.
2. (Terminal route only; the notebook uses Hugging Face.) Make a free **Kaggle** account and an API token (Account, Create New Token); you need the
   dataset id of an aligned CASIA-WebFace upload. Search with
   `kaggle datasets list -s "casia webface 112"` once you are on the instance and pick the one
   described as 112 x 112 aligned, about 10.5 K identity folders. If you prefer Hugging Face, make
   a token and use `HF_REPO` instead. Either source is checked by the `probe` step.
3. Rent one machine on vast.ai:

   | Setting | Value |
   | --- | --- |
   | GPU | 1 x RTX 5090 or 5070 Ti (16 GB is enough) |
   | Image | a PyTorch image with CUDA 12.8 or newer (RTX 50 cards do not run on older builds) |
   | RAM | 64 GB or more |
   | CPU | 8 cores or more |
   | Disk | 120 GB |

## Steps

Run these in the instance's terminal, from the repository folder. A step is safe
to run twice.

```bash
export KAGGLE_USERNAME=... KAGGLE_KEY=...   # or: export HF_TOKEN=...
export KAGGLE_SLUG=owner/dataset-name        # or: export HF_REPO=owner/dataset-name

bash scripts/train/vast.sh setup     # checks the GPU and installs everything
bash scripts/train/vast.sh probe     # downloads data, runs the P1 sanity gate
bash scripts/train/vast.sh audit     # lists training people who are also in the benchmarks
bash scripts/train/vast.sh prepare   # decodes the cleaned photos into one array (about 18 GB)
bash scripts/train/vast.sh smoke     # 300 steps of R1: proves the chain and measures speed
bash scripts/train/vast.sh r1        # full R1
bash scripts/train/vast.sh r2        # full R2
bash scripts/train/vast.sh r2-arcface  # ablation
bash scripts/train/vast.sh lighting  # exposure-fixing network on the prepared faces (about 15 min)
bash scripts/train/vast.sh emotion   # emotion model (needs FER_SLUG, see below; about 10 min)
bash scripts/train/vast.sh eval      # export both models to ONNX and score every model
bash scripts/train/vast.sh pack      # one tar file to download
```

The last two are small. `lighting` trains on the same aligned faces as the recognizers
and needs no extra download; run it after `prepare`. `emotion` needs FER2013, which is on Kaggle:
find a dataset that holds `fer2013.csv` (`kaggle datasets list -s fer2013`) and `export
FER_SLUG=owner/dataset-name` (the default `deadskull7/fer2013` was not verified). The FER+ labels
are fetched from the public FERPlus repository. The script needs only these two files; check
the layout with `ls $DATA_ROOT/fer`. Both steps write their ONNX file to
the instance's `models/` folder, which `pack` includes.

Stop after `probe` if it prints `FAIL`: the benchmark files or the loader are wrong, and nothing
else can be trusted. Stop after `smoke` and read the speed it prints; the long runs are planned from
it. A long run can be interrupted and started again with the same command: it resumes from the last
finished epoch.

## What to do afterwards

1. Download `faceguard_results.tar` (`scp -P <port> root@<host>:/workspace/fg_data/faceguard_results.tar .`)
   and **destroy the instance**: it bills until it is gone.
2. Unpack it into the repository folder. Then, on your own computer:

   ```bash
   faceguard setup --with-pretrained        # downloads P1
   python scripts/train/convert_p2.py --revision <commit>   # optional: P2 (read the script first)
   faceguard eval recognition               # LFW end to end, course set, CPU speed
   ```

## When something goes wrong

| Symptom | Cause and fix |
| --- | --- |
| `no usable GPU` in `setup` | the image has an old CUDA build; pick one with CUDA 12.8 or newer |
| `FAIL` in the P1 gate | the benchmark files differ from the standard ones, or the loader is wrong |
| `no folder of photos found` | the download has another layout; `faceguard train inspect <folder>` shows what was found |
| out of memory in `r2` | lower `batch_size` in `configs/train/r2.yaml` to 128; the learning rate scales with it |
| disk full | the instance disk is under 100 GB; the decoded array alone is about 18 GB |
