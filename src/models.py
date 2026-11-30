"""Neural network architectures and transfer-learning builders for KOA grading."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


class ConvBlock(nn.Module):
    """Standard Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d building block."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class BaselineCNN(nn.Module):
    """4-block custom CNN trained from scratch for 5-class KL grading (Grades 0–4)."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 5,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(in_channels, 32),
            ConvBlock(32, 64),
            ConvBlock(64, 128),
            ConvBlock(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        """Apply Kaiming initialisation for ReLU convolutions and unit BatchNorm."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1.0)
                nn.init.constant_(module.bias, 0.0)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def build_resnet50(
    num_classes: int = 5,
    freeze_backbone: bool = False,
    dropout: float = 0.3,
    pretrained: bool = True,
) -> nn.Module:
    """Build a ResNet-50 classifier (He et al., 2016) for 5-class KL grading."""
    weights = models.ResNet50_Weights.DEFAULT if pretrained else None
    model = models.resnet50(weights=weights)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def build_efficientnet_b0(
    num_classes: int = 5,
    freeze_backbone: bool = False,
    dropout: float = 0.3,
    pretrained: bool = True,
) -> nn.Module:
    """Build an EfficientNet-B0 classifier (Tan & Le, 2019) for 5-class KL grading."""
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)

    if freeze_backbone:
        for param in model.features.parameters():
            param.requires_grad = False

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def build_model_by_name(
    arch: str,
    num_classes: int = 5,
    freeze_backbone: bool = False,
    dropout: float = 0.3,
    pretrained: bool = True,
) -> nn.Module:
    """Instantiate a supported KOA grading model by architecture identifier."""
    key = arch.strip().lower()
    if key in {"baseline", "baseline_cnn", "baselinecnn"}:
        return BaselineCNN(in_channels=3, num_classes=num_classes, dropout=dropout)
    if key in {"resnet50", "resnet-50"}:
        return build_resnet50(
            num_classes=num_classes,
            freeze_backbone=freeze_backbone,
            dropout=dropout,
            pretrained=pretrained,
        )
    if key in {"efficientnet_b0", "efficientnet-b0", "efficientnet"}:
        return build_efficientnet_b0(
            num_classes=num_classes,
            freeze_backbone=freeze_backbone,
            dropout=dropout,
            pretrained=pretrained,
        )
    raise ValueError(f"Unsupported architecture '{arch}'.")


def build_differential_optimizer(
    model: nn.Module,
    backbone_lr: float = 1e-4,
    head_lr: float = 5e-4,
    weight_decay: float = 1e-4,
) -> torch.optim.AdamW:
    """Create AdamW with differential learning rates for backbone vs. classifier head."""
    head_attr = "fc" if hasattr(model, "fc") else "classifier"
    head_module = getattr(model, head_attr)
    head_param_ids = {id(p) for p in head_module.parameters()}

    backbone_params = [
        p for p in model.parameters() if p.requires_grad and id(p) not in head_param_ids
    ]
    head_params = [p for p in head_module.parameters() if p.requires_grad]

    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": backbone_lr})
    if head_params:
        param_groups.append({"params": head_params, "lr": head_lr})

    return torch.optim.AdamW(param_groups, weight_decay=weight_decay)


def get_gradcam_target_layer(model: nn.Module) -> nn.Module:
    """Return the final convolutional layer/block appropriate for Grad-CAM."""
    if isinstance(model, models.ResNet):
        return model.layer4[-1]
    if isinstance(model, models.EfficientNet):
        return model.features[-1]
    if isinstance(model, BaselineCNN):
        # Last ConvBlock's ReLU activation before MaxPool2d preserves 28x28 spatial grid
        return model.features[-1].block[2]
    raise ValueError(f"Cannot infer Grad-CAM target layer for model type {type(model).__name__}.")


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Return total and trainable parameter counts for a PyTorch model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
