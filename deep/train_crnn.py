"""Train the CRNN on ground-truth plate crops (stretch goal).

python -m deep.train_crnn

Run `python -m data.prepare_crops` first. Writes weights/crnn.pt.
"""

import argparse
import csv

import albumentations as A
import torch
from torch.utils.data import DataLoader, Dataset

from data.ccpd import CHARSET
from deep.crnn import CRNN, encode, greedy_decode, to_tensor
from utils.config import load_config, resolve, set_seed
from utils.image_io import read_image

# photometric only: the crops are already rectified
AUGMENT = A.Compose(
    [
        A.MotionBlur(blur_limit=(3, 7), p=0.3),
        A.GaussNoise(std_range=(0.02, 0.1), p=0.3),
        A.RandomBrightnessContrast(0.3, 0.3, p=0.5),
    ]
)


class PlateCrops(Dataset):
    def __init__(self, root, split: str, height: int, width: int, train: bool):
        with open(root / f"{split}.csv", encoding="utf-8") as f:
            self.items = [(root / split / r["file"], r["text"]) for r in csv.DictReader(f)]
        self.height, self.width, self.train = height, width, train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, text = self.items[i]
        img = read_image(path)
        if self.train:
            img = AUGMENT(image=img)["image"]
        return to_tensor(img, self.height, self.width), text


def collate(batch):
    images = torch.stack([b[0] for b in batch])
    targets = torch.tensor([k for _, t in batch for k in encode(t, CHARSET)])
    lengths = torch.tensor([len(t) for _, t in batch])
    return images, targets, lengths, [t for _, t in batch]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    c = cfg["crnn"]

    root = resolve(cfg["paths"]["processed"]) / "crops"
    train = DataLoader(
        PlateCrops(root, "train", c["height"], c["width"], train=True),
        c["batch"],
        shuffle=True,
        num_workers=args.workers,
        collate_fn=collate,
        generator=torch.Generator().manual_seed(cfg["seed"]),
    )
    val = DataLoader(
        PlateCrops(root, "val", c["height"], c["width"], train=False),
        c["batch"],
        num_workers=args.workers,
        collate_fn=collate,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CRNN(len(CHARSET) + 1).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=c["lr"])
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, max_lr=c["lr"], total_steps=c["epochs"] * len(train)
    )
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    target = resolve(cfg["deep"]["crnn_weights"])
    target.parent.mkdir(parents=True, exist_ok=True)

    best = -1.0
    for epoch in range(1, c["epochs"] + 1):
        model.train()
        total = 0.0
        for images, targets, lengths, _ in train:
            log_probs = model(images.to(device))
            input_lengths = torch.full((images.shape[0],), log_probs.shape[0], dtype=torch.long)
            loss = ctc(log_probs.cpu(), targets, input_lengths, lengths)
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimiser.step()
            scheduler.step()
            total += loss.item()

        model.eval()
        correct = seen = 0
        with torch.no_grad():
            for images, _, _, texts in val:
                preds = greedy_decode(model(images.to(device)).cpu(), CHARSET)
                correct += sum(p == t for (p, _), t in zip(preds, texts, strict=True))
                seen += len(texts)
        acc = correct / max(seen, 1)
        print(f"epoch {epoch:02d}  ctc {total / len(train):.4f}  val plate acc {acc:.4f}")
        if acc > best:
            best = acc
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "charset": CHARSET,
                    "height": c["height"],
                    "width": c["width"],
                },
                target,
            )
    print(f"best val plate accuracy {best:.4f} -> {target}")


if __name__ == "__main__":
    main()
