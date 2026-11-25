# CNN 3D Model

Modelo CNN 3D para detecção de violência em vídeos, pré-treinado no Kinetics400 e fine-tuned em RWF-2000.

## Estrutura

```
cnn3d/
├── weights/           # Pesos do fine-tuning
│   └── best_model.pth
├── configs/           # Configurações de treinamento
│   └── config.json
└── experiments/       # Métricas do fine-tuning
    └── training_history.json
```

## Dataset Utilizado

- **RWF-2000**: Fine-tuning (classificação binária violent/non-violent)
  - Localização: `dataset/RWF-2000/`

## Treinamento

O backbone (r3d_18, r2plus1d_18, mc3_18) é criado com `pretrained=True`, carregando automaticamente os pesos pré-treinados no **Kinetics400** via torchvision. O script faz apenas o fine-tuning em RWF-2000:

```bash
python train_cnn3d.py
python train_cnn3d.py --epochs 50
```

**Opções principais:**
- `--config`, `--device`, `--epochs`; os demais hiperparâmetros ficam em `configs/treino.toml`
- `model_name`: `r3d_18`, `r2plus1d_18` (padrão) ou `mc3_18` (no TOML)
- `freeze_backbone` (no TOML): congela o backbone; `feature_proj` e `classifier` continuam treináveis

O melhor modelo é salvo em `models/cnn3d/weights/best_model.pth`.

## Arquitetura

- **Backbones disponíveis**: r3d_18, r2plus1d_18, mc3_18
- **Pré-treinamento**: Kinetics400 (via torchvision `weights_enum.DEFAULT`)
- **Head**: `AdaptiveAvgPool3d (512) → Linear(512→128) → ReLU → Dropout → Linear(128→num_classes)`
- **Clip token**: `get_features()` retorna `(B, 128)`, usado como entrada de vídeo do multimodal
- **Fine-tuning**: Transfer learning com backbone congelado ou não

> O checkpoint salva `model_name`, `num_classes`, `video_feature_dim=128` e `backbone_feature_dim=512`. Checkpoints da arquitetura anterior (sem a projeção 128) são rejeitados na carga; retreine antes de usar o modelo.

> A CNN 3D é o **backbone de vídeo padrão** do modelo multimodal; o checkpoint de fine-tuning em `models/cnn3d/weights/best_model.pth` é usado automaticamente no treinamento multimodal e na avaliação (`--model video`, `--model cnn3d`, `--model multimodal`).

## Avaliação

```bash
python run_evaluation.py \
    --model cnn3d \
    --model_path models/cnn3d/weights/best_model.pth
```

As métricas, curvas ROC/PR e o resumo são salvos em `results/cnn3d/` (`metrics/`, `charts/`, `evaluation_summary.json`), junto de `robustness/`, `performance/` e `limitations/` quando o `--all` é usado.