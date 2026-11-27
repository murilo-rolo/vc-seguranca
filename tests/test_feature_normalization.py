from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.datasets.paired_dataset import PairedSurveillanceDataset
from src.evaluation import dataloaders
from src.evaluation.model_loading import load_feature_stats_for_checkpoint
from src.models.cnn3d_risk import CNN3DRiskDetector
from train_multimodal import _compute_video_feature_stats

CELL = "violent_violent_face"


def _paired_root(tmp_path, with_pose=True):
    pair = tmp_path / "paired" / "val" / CELL / "v0__f0"
    pair.mkdir(parents=True)
    torch.save(torch.zeros(2, 3, 8, 8), pair / "frames.pt")
    np.save(pair / "emotion.npy", np.full((2, 128), 3.0, dtype=np.float32))
    if with_pose:
        np.save(pair / "pose.npy", np.full((2, 17, 3), 10.0, dtype=np.float32))
    return pair


def test_dataset_normaliza_emotion_e_pose(tmp_path):
    pair = _paired_root(tmp_path)
    stats = {
        "emotion": {"mean": [1.0] * 128, "std": [2.0] * 128},
        "pose": {"mean": [5.0] * 51, "std": [4.0] * 51},
    }
    ds = PairedSurveillanceDataset(
        split="val", paired_root=str(pair.parents[2]), window_size=2,
        pose_mode="flatten", feature_stats=stats,
    )
    _, pose, emotion, _ = ds[0]
    assert torch.allclose(emotion, torch.full_like(emotion, 1.0))
    assert torch.allclose(pose, torch.full_like(pose, 1.25))


def test_dataset_nao_normaliza_pose_ausente(tmp_path):
    pair = _paired_root(tmp_path, with_pose=False)
    stats = {
        "emotion": {"mean": [1.0] * 128, "std": [2.0] * 128},
        "pose": {"mean": [5.0] * 51, "std": [4.0] * 51},
    }
    ds = PairedSurveillanceDataset(
        split="val", paired_root=str(pair.parents[2]), window_size=2,
        pose_mode="flatten", feature_stats=stats,
    )
    _, pose, emotion, _ = ds[0]
    assert torch.allclose(emotion, torch.full_like(emotion, 1.0))
    assert torch.count_nonzero(pose) == 0


def _cnn3d_stub():
    model = CNN3DRiskDetector(model_name="r3d_18", pretrained=False).eval()
    model.backbone = nn.Sequential(
        nn.Conv3d(3, 512, kernel_size=1), nn.AdaptiveAvgPool3d(1),
        nn.Flatten(), nn.Linear(512, 128),
    )
    model.feature_proj = nn.Identity()
    return model


def test_cnn3d_normaliza_token_apos_get_features():
    model = _cnn3d_stub()
    video = torch.rand(4, 3, 2, 8, 8)
    with torch.no_grad():
        raw = model.get_features(video)
    mean = raw.mean(0)
    std = raw.std(0) + 1e-6
    model.enable_feature_normalization(mean, std)
    assert "feature_mean" in model.state_dict()
    assert "feature_std" in model.state_dict()
    with torch.no_grad():
        norm = model.get_features(video)
    assert torch.allclose(norm.mean(0), torch.zeros(128), atol=1e-4)


def test_compute_video_feature_stats():
    class StubVideo:
        def get_features(self, x):
            return x[:, 0]

    batches = [
        (torch.tensor([[[1.0, 2.0]], [[3.0, 4.0]]]), None, None, None),
        (torch.tensor([[[5.0, 6.0]]]), None, None, None),
    ]
    stats = _compute_video_feature_stats(batches, StubVideo(), "cpu")
    assert stats["count"] == 3
    assert stats["mean"] == pytest.approx([3.0, 4.0])
    assert stats["std"] == pytest.approx([1.632993, 1.632993], abs=1e-5)


def test_load_feature_stats_for_checkpoint_embedded(tmp_path):
    stats = {"emotion": {"mean": [0.0], "std": [1.0]}}
    ckpt = tmp_path / "model.pth"
    torch.save({"normalize_features": True, "feature_stats": stats}, ckpt)
    assert load_feature_stats_for_checkpoint(str(ckpt)) == stats
    torch.save({"hyperparameters": {"normalize_features": True}}, ckpt)
    assert load_feature_stats_for_checkpoint(str(ckpt)) is None


def test_load_feature_stats_for_checkpoint_sem_stats_embedded(tmp_path, monkeypatch):
    ckpt = tmp_path / "model.pth"
    torch.save({"normalize_features": True}, ckpt)
    monkeypatch.setattr(
        "src.datasets.feature_stats.load_feature_stats", lambda path: None,
    )
    with pytest.raises(ValueError, match="feature_stats"):
        load_feature_stats_for_checkpoint(str(ckpt))


def test_full_model_test_loader_repassa_feature_stats(monkeypatch):
    captured = {}

    def fake_loader(**kwargs):
        captured.update(kwargs)
        return (None, None, "test_loader")

    monkeypatch.setattr(
        "src.datasets.paired_dataset.paired_root_exists", lambda: True
    )
    monkeypatch.setattr(
        "src.datasets.paired_dataset.get_paired_dataloaders", fake_loader
    )
    stats = {"emotion": {"mean": [0.0], "std": [1.0]}}
    loader = dataloaders.get_full_model_test_loader("multimodal", 8, feature_stats=stats)
    assert loader == "test_loader"
    assert captured["feature_stats"] == stats
