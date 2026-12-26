import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision import models, transforms
from torchvision.datasets import ImageFolder

from config import CLASS_NAMES, MODEL_NAMES

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def select_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def build_model(name, pretrained=False, freeze=False):
    if name not in MODEL_NAMES:
        raise ValueError(f"Unsupported model: {name}")
    if name == "resnet18":
        net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        features = net.fc.in_features
        if freeze:
            net.requires_grad_(False)
        net.fc = nn.Linear(features, len(CLASS_NAMES))
    elif name == "efficientnet_b0":
        net = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        features = net.classifier[1].in_features
        if freeze:
            net.requires_grad_(False)
        net.classifier[1] = nn.Linear(features, len(CLASS_NAMES))
    elif name == "densenet121":
        net = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT if pretrained else None)
        features = net.classifier.in_features
        if freeze:
            net.requires_grad_(False)
        net.classifier = nn.Linear(features, len(CLASS_NAMES))
    return net

def image_transform(size, training=False):
    ops = [transforms.Resize((size, size))]
    if training:
        ops.append(transforms.RandomRotation(5))
    ops += [
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
    return transforms.Compose(ops)

def dataset_at(root, split, size, training=False):
    path = Path(root) / split
    if not path.is_dir():
        raise FileNotFoundError(f"Missing split: {path}")
    dataset = ImageFolder(path, transform=image_transform(size, training))
    if set(dataset.classes) != set(CLASS_NAMES):
        raise ValueError(f"{split}: expected classes {CLASS_NAMES}, found {dataset.classes}")
    # ImageFolder sorts folder names; preserve the documented class order.
    index_map = {i: CLASS_NAMES.index(label) for i, label in enumerate(dataset.classes)}
    dataset.samples = [(p, index_map[i]) for p, i in dataset.samples]
    dataset.imgs = dataset.samples
    dataset.targets = [i for _, i in dataset.samples]
    dataset.classes = list(CLASS_NAMES)
    dataset.class_to_idx = dict(zip(CLASS_NAMES, range(len(CLASS_NAMES))))
    return dataset

def save_checkpoint(path, name, model, size, **metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    torch.save({
        "architecture": name, "classes": list(CLASS_NAMES), "image_size": size,
        "state_dict": model.state_dict(), **metadata
    }, temp)
    temp.replace(path)

def load_checkpoint(path, name, device):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["architecture"] != name or tuple(data["classes"]) != CLASS_NAMES:
        raise ValueError("Checkpoint architecture/class mapping does not match configuration")
    if not isinstance(data["image_size"], int) or not 32 <= data["image_size"] <= 1024:
        raise ValueError("Invalid checkpoint image size")
    model = build_model(name)
    model.load_state_dict(data["state_dict"], strict=True)
    model.to(device).eval()
    return model, data["image_size"], bool(data.get("synthetic_data", False))

def cam_target(model, name):
    if name == "resnet18":
        return model.layer4[-1]
    if name == "efficientnet_b0":
        return model.features[-1]
    if name == "densenet121":
        return model.features.norm5
    raise ValueError("Unsupported model")
