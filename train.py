import argparse
import json
import random
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from config import CHECKPOINTS, IMAGE_SIZE, MODEL_NAMES
from modeling import build_model, dataset_at, save_checkpoint, seed_everything, select_device

def run_epoch(model, loader, loss_fn, device, optimizer=None, freeze=False):
    training = optimizer is not None
    model.train(training)
    # When frozen, avoid modifying BatchNorm running stats in the backbone.
    if training and freeze:
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
    loss_sum = correct = total = 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = loss_fn(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total += labels.size(0)
            loss_sum += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
    return {"loss": loss_sum / total, "accuracy": correct / total}

def main():
    parser = argparse.ArgumentParser(description="Train a selectable image classifier")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", choices=MODEL_NAMES, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-per-class", type=int, default=0, help="Cap training images per class (0 = use all)")
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--from-scratch", action="store_true")
    parser.add_argument("--output", type=Path, default=CHECKPOINTS)
    args = parser.parse_args()
    if args.limit_per_class < 0 or min(args.epochs, args.batch_size) < 1 or not 32 <= args.image_size <= 1024 or args.lr <= 0:
        parser.error("Invalid epochs, batch size, image size or learning rate")
    seed_everything(args.seed)
    device = select_device()
    train = dataset_at(args.data, "train", args.image_size, True)
    val = dataset_at(args.data, "val", args.image_size)
    manifest_path = args.data / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else None
    if args.limit_per_class:
        groups = {}
        for i, label in enumerate(train.targets):
            groups.setdefault(label, []).append(i)
        rng = random.Random(args.seed)
        indices = []
        for _, group in sorted(groups.items()):
            rng.shuffle(group)
            indices.extend(group[:args.limit_per_class])
        train = Subset(train, indices)
    generator = torch.Generator().manual_seed(args.seed)
    loaders = [
        DataLoader(train, batch_size=args.batch_size, shuffle=True, generator=generator),
        DataLoader(val, batch_size=args.batch_size),
    ]
    net = build_model(args.model, not args.from_scratch, args.freeze_backbone).to(device)
    optimizer = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()
    synthetic = (args.data / ".synthetic-data").is_file()
    best = -1
    history = []
    print(f"Training {args.model} on {device}: {len(train)} train, {len(val)} validation")
    for epoch in range(1, args.epochs + 1):
        train_stats = run_epoch(net, loaders[0], loss_fn, device, optimizer, args.freeze_backbone)
        val_stats = run_epoch(net, loaders[1], loss_fn, device)
        entry = {"epoch": epoch, "train": train_stats, "validation": val_stats}
        history.append(entry)
        print(json.dumps(entry))
        if val_stats["accuracy"] > best:
            best = val_stats["accuracy"]
            save_checkpoint(args.output / f"{args.model}.pt", args.model, net, args.image_size,
                            epoch=epoch, validation_accuracy=best, seed=args.seed,
                            pretrained=not args.from_scratch, frozen=args.freeze_backbone, synthetic_data=synthetic,
                            training_images=len(train), validation_images=len(val), limit_per_class=args.limit_per_class,
                            dataset_manifest=manifest)
    (args.output / f"{args.model}_history.json").write_text(json.dumps(history, indent=2))
    print(f"Best validation checkpoint: {args.output / (args.model + '.pt')}")
if __name__ == "__main__":
    main()
