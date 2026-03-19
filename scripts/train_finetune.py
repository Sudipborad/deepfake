"""Fine-tune Light/Heavy classifiers on FaceForensics video folders.

Expected dataset layout:
    dataset/faceforensics/
        real/*.mp4
        fake/*.mp4

Example:
    python scripts/train_finetune.py --mode light --epochs 5 --batch-size 8
    python scripts/train_finetune.py --mode heavy --epochs 5 --batch-size 4
"""

from __future__ import annotations

import argparse
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.efficientnet_light import load_light_model
from core.vit_heavy import load_heavy_model


@dataclass
class VideoItem:
    path: Path
    label: int


class VideoFrameDataset(Dataset):
    def __init__(self, items: list[VideoItem], image_size: int, train: bool) -> None:
        self.items = items
        self.train = train
        self.tf = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=0.5 if train else 0.0),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self) -> int:
        return len(self.items)

    def _read_frame(self, path: Path):
        cap = cv2.VideoCapture(str(path))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count <= 0:
            ok, frame = cap.read()
            cap.release()
            return frame if ok else None

        if self.train:
            target_idx = random.randint(0, max(0, frame_count - 1))
        else:
            target_idx = frame_count // 2

        cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            return None
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def __getitem__(self, idx: int):
        item = self.items[idx]
        frame = self._read_frame(item.path)
        if frame is None:
            frame = (torch.zeros(3, 224, 224).permute(1, 2, 0).numpy() * 255).astype("uint8")
        x = self.tf(frame)
        y = torch.tensor(item.label, dtype=torch.long)
        return x, y


def collect_items(data_root: Path) -> list[VideoItem]:
    real_dir = data_root / "real"
    fake_dir = data_root / "fake"
    exts = {".mp4", ".avi", ".mov", ".mkv"}

    items: list[VideoItem] = []
    for p in sorted(real_dir.glob("*")):
        if p.suffix.lower() in exts:
            items.append(VideoItem(path=p, label=0))
    for p in sorted(fake_dir.glob("*")):
        if p.suffix.lower() in exts:
            items.append(VideoItem(path=p, label=1))
    return items


def split_items(items: list[VideoItem], train_ratio: float, seed: int) -> tuple[list[VideoItem], list[VideoItem]]:
    rng = random.Random(seed)
    items_copy = items[:]
    rng.shuffle(items_copy)
    cut = int(len(items_copy) * train_ratio)
    return items_copy[:cut], items_copy[cut:]


def build_model(mode: str):
    if mode == "heavy":
        model = load_heavy_model()
        if model is None:
            raise RuntimeError("Unable to load heavy model")
        in_features = model.heads.head.in_features
        model.heads.head = nn.Linear(in_features, 2)
        image_size = 224
    else:
        model = load_light_model()
        if model is None:
            raise RuntimeError("Unable to load light model")
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, 2)
        image_size = 380
    return model, image_size


def evaluate(model, loader, device):
    model.eval()
    total = 0
    correct = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            pred = torch.argmax(logits, dim=1)
            total += y.numel()
            correct += (pred == y).sum().item()
    return (correct / total) if total else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune deepfake classifier")
    parser.add_argument("--mode", choices=["light", "heavy"], default="light")
    parser.add_argument("--data-root", default="dataset/faceforensics")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    data_root = Path(args.data_root)
    items = collect_items(data_root)
    if len(items) < 2:
        raise RuntimeError(f"Not enough videos found in {data_root}/real and {data_root}/fake")

    train_items, val_items = split_items(items, args.train_ratio, args.seed)
    if not val_items:
        raise RuntimeError("Validation split is empty; lower train-ratio or add more data")

    model, image_size = build_model(args.mode)

    train_ds = VideoFrameDataset(train_items, image_size=image_size, train=True)
    val_ds = VideoFrameDataset(val_items, image_size=image_size, train=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    out_path = models_dir / ("efficientnet_b4_finetuned.pth" if args.mode == "light" else "vit_b16_finetuned.pth")

    best_val_acc = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item())

        val_acc = evaluate(model, val_loader, device)
        avg_loss = running_loss / max(1, len(train_loader))
        print(f"epoch={epoch}/{args.epochs} loss={avg_loss:.4f} val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), out_path)
            print(f"[checkpoint] saved -> {out_path} (val_acc={best_val_acc:.4f})")

    print(f"done. best_val_acc={best_val_acc:.4f}")


if __name__ == "__main__":
    main()
