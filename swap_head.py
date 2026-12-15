"""Adapted from Huypham251/Face-X-Ray-Improved, bfcb3c3, feature_head/."""
from pathlib import Path

import torch
from torch import nn


DEFAULT_HEAD = Path(__file__).resolve().parent / "checkpoints/feature_head/swap_classifier/head.pt"
RUN_HEAD = "swap_head.pt"
FEATURE_NAMES = [
    f"b{i}_{stat}_{channel}"
    for i, channels in enumerate((18, 36, 72, 144))
    for stat in ("avg", "max")
    for channel in range(channels)
] + ["xray_mean", "xray_top1pct_mean", "xray_max"]


def pool_features(branches, mask):
    pooled = [v for branch in branches for v in (branch.mean((2, 3)), branch.amax((2, 3)))]
    flat = mask.flatten(1)
    k = max(1, flat.size(1) // 100)
    stats = torch.stack((flat.mean(1), flat.topk(k, 1).values.mean(1), flat.amax(1)), 1)
    return torch.cat([*pooled, stats], 1)


class SwapHead(nn.Module):
    def __init__(self, path):
        super().__init__()
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["feature_names"] != FEATURE_NAMES:
            raise ValueError(f"Incompatible Face X-Ray feature order in {path}")
        for key in ("mean", "std", "weight"):
            value = state[key].double()
            if value.shape != (len(FEATURE_NAMES),) or not torch.isfinite(value).all():
                raise ValueError(f"Invalid {key} in {path}")
            self.register_buffer(key, value)
        self.bias = float(state["bias"])
        if (self.std <= 0).any() or not torch.isfinite(torch.tensor(self.bias)):
            raise ValueError(f"Invalid normalization or bias in {path}")

    def forward(self, features):
        normalized = (features.double() - self.mean) / self.std
        return (normalized @ self.weight + self.bias).to(features.dtype)


def fit_swap_head(model, loader, device, output):
    """Fit a matching classifier after selecting and freezing the best backbone."""
    model.eval()
    rows, targets = [], []
    with torch.no_grad():
        for images, _, labels in loader:
            _, features = model(images.to(device), return_features=True)
            rows.append(features.cpu())
            targets.append(labels.flatten().cpu())
    if not rows:
        raise ValueError("Swap training requires a nonempty loader")
    x = torch.cat(rows).double()
    y = torch.cat(targets).double()
    if set(y.unique().tolist()) != {0, 1}:
        raise ValueError("Swap training requires both real and manipulated faces")
    std, mean = torch.std_mean(x, dim=0, unbiased=False)
    std[std < 1e-8] = 1
    x = (x - mean) / std
    weights = 0.5 / torch.bincount(y.long())[y.long()].double()
    weight = torch.zeros(x.size(1), dtype=torch.float64, requires_grad=True)
    bias = torch.zeros((), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([weight, bias], max_iter=500, line_search_fn="strong_wolfe",
                                  tolerance_grad=1e-9, tolerance_change=1e-12)

    def closure():
        optimizer.zero_grad()
        losses = nn.functional.binary_cross_entropy_with_logits(x @ weight + bias, y, reduction="none")
        # L2 strength selected by the upstream v3 validation sweep.
        loss = weights @ losses + 0.5 * 0.001 * weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    temporary = Path(output).with_suffix(".pt.tmp")
    torch.save(dict(weight=weight.detach(), bias=bias.item(), mean=mean, std=std,
                    feature_names=FEATURE_NAMES), temporary)
    temporary.replace(output)
