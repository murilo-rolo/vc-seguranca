"""
Modelo CNN 3D para detecção de risco/violência em vídeos.
"""

from typing import Optional, Literal

import torch
import torch.nn as nn
import torchvision.models.video as video_models

from .checkpoints import extract_state_dict

PROJECTED_FEATURE_DIM = 128

_AVAILABLE_MODELS = {
    "r3d_18": "R3D_18_Weights",
    "r2plus1d_18": "R2Plus1D_18_Weights",
    "mc3_18": "MC3_18_Weights",
}


def ensure_channels_first(x: torch.Tensor) -> torch.Tensor:
    """
    Converte clips frame-last (B, T, C, H, W) para o formato torchvision
    (B, C, T, H, W). Tensores já em (B, C, T, H, W) são devolvidos iguais.
    """
    if x.dim() == 5 and x.shape[1] != 3 and x.shape[2] == 3:
        x = x.permute(0, 2, 1, 3, 4)
    return x


def _create_backbone(model_name: str, pretrained: bool) -> nn.Module:
    constructor = getattr(video_models, model_name)
    weights = None
    if pretrained:
        weights_enum = getattr(video_models, _AVAILABLE_MODELS[model_name], None)
        if weights_enum is not None:
            try:
                weights = weights_enum.DEFAULT
            except Exception:
                weights = None
    return constructor(weights=weights)


def _strip_classifier(backbone: nn.Module) -> tuple[nn.Module, int]:
    """
    Remove a camada final (Linear) do backbone e retorna (backbone, dim bruta).

    A remoção usa Sequential(*children[:-1]) para preservar as chaves dos
    checkpoints já treinados (backbone.0.*, backbone.1.*, ...).
    """
    for attr in ("fc", "head"):
        head = getattr(backbone, attr, None)
        if isinstance(head, nn.Linear):
            feature_dim = head.in_features
            children = list(backbone.children())
            if children and children[-1] is head:
                return nn.Sequential(*children[:-1]), feature_dim
    children = list(backbone.children())
    if children and isinstance(children[-1], nn.Linear):
        return nn.Sequential(*children[:-1]), children[-1].in_features
    return backbone, 512


def _checkpoint_architecture(checkpoint) -> tuple[str, int]:
    """Lê arquitetura/metadados de um checkpoint CNN3D já com a projeção 128."""
    state = extract_state_dict(checkpoint)
    if (
        not isinstance(checkpoint, dict)
        or checkpoint.get("video_feature_dim") != PROJECTED_FEATURE_DIM
        or not isinstance(state, dict)
        or "feature_proj.weight" not in state
    ):
        raise ValueError(
            "Checkpoint CNN3D legado ou sem metadados: a arquitetura atual usa "
            "uma projeção 512→128. Retreine o modelo com train_cnn3d.py."
        )
    model_name = checkpoint.get("model_name") or checkpoint.get("backbone") or "r2plus1d_18"
    return model_name, int(checkpoint.get("num_classes", 2))


class CNN3DRiskDetector(nn.Module):
    """
    Modelo CNN 3D para detecção de risco/violência.

    Input: (batch, T, C, H, W) ou (batch, C, T, H, W) — auto-detectado.
    Output: Logits (batch, num_classes); clip token de 128 dims via get_features.
    """

    def __init__(
        self,
        model_name: Literal["r3d_18", "r2plus1d_18", "mc3_18"] = "r2plus1d_18",
        num_classes: int = 2,
        pretrained: bool = True,
        dropout: float = 0.3,
        freeze_backbone: bool = False,
    ):
        super().__init__()

        self.model_name = model_name
        self.num_classes = num_classes
        self.pretrained = pretrained
        self.num_frames = 16

        backbone = _create_backbone(model_name, pretrained)
        self.backbone, self.backbone_feature_dim = _strip_classifier(backbone)
        self.feature_dim = PROJECTED_FEATURE_DIM

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        self.feature_proj = nn.Linear(self.backbone_feature_dim, self.feature_dim)
        nn.init.xavier_uniform_(self.feature_proj.weight)
        nn.init.constant_(self.feature_proj.bias, 0)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.feature_dim, num_classes)
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.constant_(self.classifier.bias, 0)

    def enable_feature_normalization(self, mean, std) -> None:
        device = next(self.parameters()).device
        mean = torch.as_tensor(mean, dtype=torch.float32, device=device).reshape(-1)
        std = torch.as_tensor(std, dtype=torch.float32, device=device).reshape(-1)
        if mean.numel() != self.feature_dim or std.numel() != self.feature_dim:
            raise ValueError(
                f"Stats do token devem ter {self.feature_dim} dims; "
                f"recebido mean={mean.numel()}, std={std.numel()}"
            )
        std = std.clamp_min(1e-6)
        if "feature_mean" in self._buffers:
            self.feature_mean.copy_(mean)
            self.feature_std.copy_(std)
        else:
            self.register_buffer("feature_mean", mean)
            self.register_buffer("feature_std", std)

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extrai o clip token (batch, 128) projetado do backbone, antes de dropout
        e classificador — usado também pelo modelo multimodal.
        """
        features = self.backbone(ensure_channels_first(x))
        if features.dim() > 2:
            features = features.flatten(1)
        features = self.activation(self.feature_proj(features))
        if "feature_mean" in self._buffers:
            features = (features - self.feature_mean) / self.feature_std
        return features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.dropout(self.get_features(x)))


def create_cnn3d_model(
    model_name: Literal["r3d_18", "r2plus1d_18", "mc3_18"] = "r2plus1d_18",
    num_classes: int = 2,
    pretrained: bool = True,
    dropout: float = 0.3,
    freeze_backbone: bool = False,
    checkpoint_path: Optional[str] = None,
    num_frames: int = 16,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> CNN3DRiskDetector:
    """Cria o modelo CNN 3D (sem pesos Kinetics quando há checkpoint customizado)."""
    checkpoint = None
    if checkpoint_path is not None:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model_name, num_classes = _checkpoint_architecture(checkpoint)

    model = CNN3DRiskDetector(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=pretrained and checkpoint is None,
        dropout=dropout,
        freeze_backbone=freeze_backbone,
    )
    model.num_frames = num_frames

    if checkpoint is not None:
        model.load_state_dict(extract_state_dict(checkpoint))
        print(f"✓ Checkpoint carregado de: {checkpoint_path}")

    return model.to(device)
