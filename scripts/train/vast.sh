#!/usr/bin/env bash
# One entry point for every GPU-side step of Phases 3 and 4, run on a rented vast.ai instance.
# The same steps exist as a notebook (scripts/train/vast_training.ipynb), which is easier to follow.
#
#   bash scripts/train/vast.sh setup        install FaceGuard and the training tools
#   bash scripts/train/vast.sh probe        G3.0  download data, check it, run the P1 sanity gate
#   bash scripts/train/vast.sh audit        G3.1  find training people who are also in the benchmarks
#   bash scripts/train/vast.sh prepare      decode the cleaned dataset into one array
#   bash scripts/train/vast.sh smoke        G3.2a short R1 run: proves the whole chain on this GPU
#   bash scripts/train/vast.sh r1           G3.2b full R1
#   bash scripts/train/vast.sh r2           G3.3  full R2 (AdaFace)
#   bash scripts/train/vast.sh r2-arcface   G3.4  ablation: R2 with ArcFace
#   bash scripts/train/vast.sh lighting     Phase 4  train the exposure-fixing network on the aligned faces
#   bash scripts/train/vast.sh emotion      Phase 4  train the emotion model on FER2013 + FER+ labels
#   bash scripts/train/vast.sh eval         G3.5  export r1/r2 to ONNX and score every model
#   bash scripts/train/vast.sh pack         tar the results so you can download them
#
# Settings (environment variables, all optional):
#   KAGGLE_SLUG   Kaggle dataset id of the aligned CASIA-WebFace, e.g. owner/dataset-name
#   HF_REPO       Hugging Face dataset id to use instead of Kaggle
#   FER_SLUG      Kaggle dataset id that holds fer2013.csv (default deadskull7/fer2013, unverified)
#   DATA_ROOT     where data lives (default /workspace/fg_data)
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/workspace/fg_data}"
RAW="$DATA_ROOT/casia_raw"
ARRAYS="$DATA_ROOT/train_arrays"
BINS="$DATA_ROOT/benchmarks"
MODELS="${FACEGUARD_MODELS_DIR:-$DATA_ROOT/models}"
RESULTS="$DATA_ROOT/results"
CKPT="$DATA_ROOT/checkpoints"
export FACEGUARD_MODELS_DIR="$MODELS"

say() { printf '\n== %s\n' "$*"; }
need_source() {
  [ -f "$DATA_ROOT/source_root.txt" ] || { echo "run 'probe' first"; exit 1; }
  SOURCE="$(cat "$DATA_ROOT/source_root.txt")"
}

cmd="${1:-help}"
case "$cmd" in
  setup)
    say "GPU"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
    pip install -q -U pip
    pip install -q -e ".[export]" onnxruntime kaggle huggingface_hub
    python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("no usable GPU: pick an image with CUDA 12.8 or newer for RTX 50-series cards")
print("capability", torch.cuda.get_device_capability(0), "bf16", torch.cuda.is_bf16_supported())
x = torch.randn(64, 64, device="cuda"); print("matmul ok", float((x @ x).sum()) == float((x @ x).sum()))
PY
    mkdir -p "$DATA_ROOT" "$MODELS" "$RESULTS" "$CKPT"
    df -h "$DATA_ROOT" | tail -1
    ;;

  probe)
    mkdir -p "$RAW" "$BINS" "$MODELS" "$RESULTS"
    say "benchmark files (LFW, CFP-FP, AgeDB-30)"
    python - <<PY
from huggingface_hub import hf_hub_download
for name in ("lfw.bin", "cfp_fp.bin", "agedb_30.bin"):
    print(hf_hub_download("gaunernst/face-recognition-eval", name, repo_type="dataset", local_dir="$BINS"))
PY
    say "pretrained P1 (non-commercial reference)"
    faceguard setup --with-pretrained
    say "training photos"
    if [ -n "${KAGGLE_SLUG:-}" ]; then
      kaggle datasets download -d "$KAGGLE_SLUG" -p "$RAW" --unzip
    elif [ -n "${HF_REPO:-}" ]; then
      python -c "from huggingface_hub import snapshot_download; print(snapshot_download('$HF_REPO', repo_type='dataset', local_dir='$RAW'))"
    else
      echo "set KAGGLE_SLUG (find it with: kaggle datasets list -s 'casia webface 112') or HF_REPO"; exit 1
    fi
    faceguard train inspect "$RAW" | tee "$RESULTS/inspect.txt"
    sed -n 's/^people folders: //p' "$RESULTS/inspect.txt" > "$DATA_ROOT/source_root.txt"
    say "sanity gate: P1 must reach about 99.7 percent on LFW with our loader"
    faceguard eval recognition --models p1 --bins "$BINS" --lfw /nonexistent --course /nonexistent \
      --out "$RESULTS/p1_gate" --threads 4
    python scripts/train/check_gate.py "$RESULTS/p1_gate/summary.json" p1 lfw 0.997
    ;;

  audit)
    need_source
    faceguard train audit-overlap --source "$SOURCE" --bins "$BINS" --out "$RESULTS/overlap" --threads 8
    ;;

  prepare)
    need_source
    EXCL=()
    if [ -f "$RESULTS/overlap/exclude.txt" ]; then EXCL=(--exclude "$RESULTS/overlap/exclude.txt"); fi
    faceguard train prepare --source "$SOURCE" --out "$ARRAYS" "${EXCL[@]}" --workers 16
    ;;

  smoke)
    faceguard train run configs/train/r1.yaml --data-dir "$ARRAYS" --bench-dir "$BINS" \
      --out-dir "$CKPT/smoke" --epochs 1 --max-steps 300 --no-resume
    faceguard export recognition --checkpoint "$CKPT/smoke/best.pt" --name r1 --out "$CKPT/smoke/r1.onnx"
    ;;

  r1|r2|r2-arcface)
    cfg="configs/train/${cmd//-/_}.yaml"
    faceguard train run "$cfg" --data-dir "$ARRAYS" --bench-dir "$BINS" --out-dir "$CKPT/${cmd//-/_}"
    ;;

  lighting)
    faceguard train lighting --data "$ARRAYS" --out "$CKPT/lighting" --steps 8000 --batch-size 128
    ;;

  emotion)
    FER="$DATA_ROOT/fer"; mkdir -p "$FER"
    if [ ! -f "$FER/fer2013.csv" ]; then
      kaggle datasets download -d "${FER_SLUG:-deadskull7/fer2013}" -p "$FER" --unzip
    fi
    [ -f "$FER/fer2013.csv" ] || { echo "fer2013.csv not found in $FER (set FER_SLUG, see docs/TRAINING.md)"; exit 1; }
    [ -f "$FER/fer2013new.csv" ] || curl -fsSL -o "$FER/fer2013new.csv" \
      https://raw.githubusercontent.com/microsoft/FERPlus/master/fer2013new.csv
    faceguard train emotion --fer "$FER/fer2013.csv" --labels "$FER/fer2013new.csv" \
      --out "$CKPT/emotion" --epochs 60
    ;;

  eval)
    for m in r1 r2; do
      if [ -f "$CKPT/$m/best.pt" ]; then
        faceguard export recognition --checkpoint "$CKPT/$m/best.pt" --name "$m"
      fi
    done
    [ -f "$MODELS/p2_adaface_ir101.onnx" ] || echo "note: p2 not converted yet (scripts/train/convert_p2.py)"
    faceguard eval recognition --models r1,r2,p1,p2 --bins "$BINS" --lfw /nonexistent \
      --course /nonexistent --out "$RESULTS/eval" --threads 8
    ;;

  pack)
    out="$DATA_ROOT/faceguard_results.tar"
    (cd "$DATA_ROOT" && tar -cf "$out" --exclude='models/p1_*' --exclude='*.part' results models \
      $(ls checkpoints/*/summary.json checkpoints/*/train_log.csv checkpoints/*/config.json \
           checkpoints/*/best.pt checkpoints/*/last.pt checkpoints/*/history.json \
           checkpoints/*/metrics.json 2>/dev/null))
    ls -lh "$out"; echo "download it, for example: scp -P <port> root@<host>:$out ."
    ;;

  *) sed -n '2,23p' "$0" ;;
esac
