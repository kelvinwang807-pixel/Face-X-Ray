from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms
from swap_head import DEFAULT_HEAD, RUN_HEAD, SwapHead

CHECKPOINT = "best_real_vs_synthetic_efficientnet_b0.pth"


def preprocessing(training=False):
    crop = [transforms.RandomCrop(224), transforms.RandomHorizontalFlip()] if training else [transforms.CenterCrop(224)]
    return transforms.Compose([
        transforms.Resize((256, 256), antialias=True),
        *crop,
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def efficientnet(pretrained=False):
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    return model


def train_synthetic(root, output, device, epochs=10):
    train = datasets.ImageFolder(root, transform=preprocessing(training=True))
    if train.class_to_idx != {"real": 0, "synthetic": 1}:
        raise ValueError(f"Expected real/ and synthetic/ in {root}, found {train.classes}")
    val = datasets.ImageFolder(root, transform=preprocessing())
    order = torch.randperm(len(train), generator=torch.Generator().manual_seed(42)).tolist()
    cut = int(0.8 * len(order))
    train_loader = DataLoader(Subset(train, order[:cut]), batch_size=32, shuffle=True)
    val_loader = DataLoader(Subset(val, order[cut:]), batch_size=32)
    model = efficientnet(pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    best = -1
    for epoch in range(epochs):
        model.train()
        for images, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(images.to(device))
            nn.functional.cross_entropy(logits, labels.to(device)).backward()
            optimizer.step()
        scheduler.step()
        model.eval()
        correct = 0
        with torch.inference_mode():
            for images, labels in val_loader:
                correct += (model(images.to(device)).argmax(1).cpu() == labels).sum().item()
        print(f"EfficientNet epoch {epoch+1}/{epochs}, validation {correct}/{len(val_loader.dataset)}", flush=True)
        if correct > best:
            temporary = output / (CHECKPOINT + ".tmp")
            torch.save(model.state_dict(), temporary)
            temporary.replace(output / CHECKPOINT)
            best = correct


class CombinedDetector(nn.Module):
    def __init__(self, xray, synthetic, swap_head=None):
        super().__init__()
        self.xray = xray
        self.synthetic = synthetic
        self.swap_head = swap_head
        self.resize = transforms.Resize((256, 256), antialias=True)
        self.crop = transforms.CenterCrop(224)
        self.normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    def forward(self, images, synthetic_rgb=None):
        """images are HRNet inputs; synthetic_rgb may supply original RGB crops in [0,1]."""
        if self.swap_head is None:
            mask, xray_logits = self.xray(images)
            xray_margin = xray_logits[:, 1] - xray_logits[:, 0]
        else:
            mask, features = self.xray(images, return_features=True)
            xray_margin = self.swap_head(features)
        rgb = images if synthetic_rgb is None else synthetic_rgb
        pixels = self.resize(rgb.mul(255).round().to(torch.uint8))
        inputs = self.normalize(self.crop(pixels).float().div(255))
        synthetic_logits = self.synthetic(inputs)
        # The binary fake probability is sigmoid(fake_logit - real_logit).
        synthetic_margin = synthetic_logits[:, 1] - synthetic_logits[:, 0]
        margin = torch.maximum(xray_margin, synthetic_margin)
        return mask, torch.stack((torch.zeros_like(margin), margin), dim=1)


def load_combined(xray, checkpoint, device, swap_checkpoint=DEFAULT_HEAD):
    synthetic = efficientnet()
    synthetic.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    head = SwapHead(swap_checkpoint) if swap_checkpoint is not None else None
    return CombinedDetector(xray, synthetic, head).to(device).eval()


def load_for_inference(xray, args, device):
    run = Path(args.ckpt_dir)
    head = run / RUN_HEAD
    return load_combined(xray, args.synthetic_checkpoint or run / CHECKPOINT, device,
                         args.swap_head or (head if head.is_file() else DEFAULT_HEAD))
