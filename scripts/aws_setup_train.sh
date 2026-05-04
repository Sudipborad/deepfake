#!/usr/bin/env bash
set -euo pipefail

# AWS EC2 free-tier friendly training bootstrap for Deepfake-Verification.
# Usage example:
#   chmod +x scripts/aws_setup_train.sh
#   ./scripts/aws_setup_train.sh --mode light --epochs 3 --batch-size 2 --data-root dataset/faceforensics

REPO_URL="https://github.com/Ansh28104/Deepfake-Verification.git"
PROJECT_DIR="$HOME/Deepfake-Verification"
PYTHON_BIN="python3"

MODE="light"
EPOCHS="3"
BATCH_SIZE="2"
DATA_ROOT="dataset/faceforensics"
EXTRA_DATA_ROOT=""
SKIP_APT="0"

print_help() {
  cat <<'EOF'
aws_setup_train.sh

Options:
  --mode <light|heavy>         Model variant (default: light)
  --epochs <n>                 Number of epochs (default: 3)
  --batch-size <n>             Batch size (default: 2)
  --data-root <path>           Dataset root (default: dataset/faceforensics)
  --extra-data-root <path>     Optional second dataset root
  --project-dir <path>         Project directory (default: ~/Deepfake-Verification)
  --repo-url <url>             Git repository URL
  --skip-apt                   Skip apt update/install
  -h, --help                   Show help

Notes:
  1) Run this on Ubuntu EC2 instance.
  2) For free tier, CPU-only training is expected and slower than GPU.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      MODE="$2"; shift 2 ;;
    --epochs)
      EPOCHS="$2"; shift 2 ;;
    --batch-size)
      BATCH_SIZE="$2"; shift 2 ;;
    --data-root)
      DATA_ROOT="$2"; shift 2 ;;
    --extra-data-root)
      EXTRA_DATA_ROOT="$2"; shift 2 ;;
    --project-dir)
      PROJECT_DIR="$2"; shift 2 ;;
    --repo-url)
      REPO_URL="$2"; shift 2 ;;
    --skip-apt)
      SKIP_APT="1"; shift ;;
    -h|--help)
      print_help
      exit 0 ;;
    *)
      echo "Unknown option: $1"
      print_help
      exit 1 ;;
  esac
done

if [[ "$MODE" != "light" && "$MODE" != "heavy" ]]; then
  echo "Error: --mode must be 'light' or 'heavy'"
  exit 1
fi

if [[ "$SKIP_APT" == "0" ]]; then
  echo "[1/8] Updating system packages..."
  sudo apt update -y
  sudo apt upgrade -y

  echo "[2/8] Installing system dependencies..."
  sudo apt install -y git ffmpeg curl wget python3 python3-venv python3-pip
else
  echo "[1/8] Skipping apt steps as requested."
fi

if [[ ! -d "$PROJECT_DIR/.git" ]]; then
  echo "[3/8] Cloning repository..."
  git clone "$REPO_URL" "$PROJECT_DIR"
else
  echo "[3/8] Repository already exists. Pulling latest..."
  git -C "$PROJECT_DIR" pull --ff-only || true
fi

cd "$PROJECT_DIR"

echo "[4/8] Creating virtual environment..."
if [[ ! -d "venv" ]]; then
  "$PYTHON_BIN" -m venv venv
fi
# shellcheck disable=SC1091
source venv/bin/activate

echo "[5/8] Installing Python dependencies..."
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

echo "[6/8] Verifying runtime..."
python - << 'PY'
import torch
print('PyTorch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
PY

echo "[7/8] Validating dataset path..."
if [[ ! -d "$DATA_ROOT" ]]; then
  echo "Error: dataset path does not exist: $DATA_ROOT"
  echo "Set --data-root correctly (relative to project root or absolute path)."
  exit 1
fi

echo "[8/8] Starting training..."
mkdir -p logs
TRAIN_LOG="logs/train_${MODE}_$(date +%Y%m%d_%H%M%S).log"

CMD=(python scripts/train_finetune.py --mode "$MODE" --epochs "$EPOCHS" --batch-size "$BATCH_SIZE" --data-root "$DATA_ROOT")
if [[ -n "$EXTRA_DATA_ROOT" ]]; then
  CMD+=(--data-root "$EXTRA_DATA_ROOT")
fi

echo "Command: ${CMD[*]}"
"${CMD[@]}" 2>&1 | tee "$TRAIN_LOG"

echo "Training complete."
echo "Log file: $TRAIN_LOG"
echo "Saved checkpoints in models/:"
ls -lh models || true
