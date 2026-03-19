# Deepfake Verifier

Real-time deepfake-aware identity verification with dual-mode inference (Light/Heavy), blink-based liveness support, and a fusion verdict engine.

## Project Structure

- `main.py`: Entry point and orchestrator loop.
- `config.py`: Runtime settings (mode, thresholds, durations).
- `core/`: Detection, inference, fusion, and camera modules.
- `display/`: Renderer and reusable visual components.
- `models/`: Fine-tuned model weights (`.pth`) to be added.
- `dataset/`: Training and evaluation assets.
- `tests/`: Unit and integration tests.

## Quick Start

1. Create and activate a virtual environment.
2. Install dependencies:
   - `pip install -r requirements.txt`
3. Run:
   - `python main.py`

## Add Fine-Tuned Weights

Place your checkpoints in `models/` with these filenames:

- `models/efficientnet_b4_finetuned.pth`
- `models/vit_b16_finetuned.pth`

If files are missing, the app falls back to base pretrained backbones and logs a startup message.

To verify checkpoint files:

- `python scripts/verify_checkpoints.py`

Download from Hugging Face Hub:

- `python scripts/download_hf_checkpoints.py --light-repo <repo_id> --light-file <file.pth> --heavy-repo <repo_id> --heavy-file <file.pth>`

Note: `InferenceClient.image_classification(...)` calls hosted inference and does not download `.pth` checkpoints.

To force app startup only when fine-tuned weights are loaded, set in `config.py`:

- `require_finetuned_weights = True`

## Continue Fine-Tuning

Train Light model:

- `python scripts/train_finetune.py --mode light --epochs 5 --batch-size 8`

Train Heavy model:

- `python scripts/train_finetune.py --mode heavy --epochs 5 --batch-size 4`

Both commands save best checkpoints directly into `models/` with app-compatible filenames.

## Runtime Controls

- `Q`: Quit
- `M`: Toggle model mode (`light` <-> `heavy`)
- `R`: Reset current verification session

## Roadmap Alignment

Current scaffold aligns with the architecture roadmap:

- Separation of concerns by module.
- Config-driven mode switching (`light` / `heavy`).
- Fusion engine with state machine and weighted risk score.
- Display layer separated from core logic.

## Notes

- Model preprocessing and forward pass are implemented. If a loaded model has a non-binary head (for example ImageNet classes), the engine intentionally returns a neutral score (`0.5`) until fine-tuned deepfake weights are connected.
- If `mediapipe` or `torchvision` are unavailable, the app stays in safe fallback behavior instead of crashing.
