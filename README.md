# Glioma: Segmentação de Sub-regiões + Graduação (SAM 2 / MedSAM + Atenção + LoRA)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Bappoz/glioma-seg-grad/blob/main/notebooks/colab_glioma.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Projeto final de Visão Computacional Avançada — FCTE/UnB.
Pipeline modular em PyTorch de **duas etapas acopladas**: **(A) segmenta** as
sub-regiões do tumor (necrose/NCR, edema/ED, tumor ativo/ET) e **(B) gradua** a
lesão (LGG × HGG) **a partir da máscara segmentada**. A graduação depende
explicitamente da segmentação — o projeto **não é** um classificador de imagem isolado.

> **Comece por aqui:** abra `notebooks/colab_glioma.ipynb` no Colab (T4). Ele roda
> ponta-a-ponta em dados **sintéticos** (sem download) e, com uma flag, treina no
> **BraTS real**. Todas as figuras/tabelas do relatório saem de lá — o notebook
> aqui vai **sem saídas**; as execuções reais estão exportadas em
> [`results/`](results/) (PDF) e resumidas em [Resultados](#resultados-brats-2020--execução-real-na-t4).

## Resultados (BraTS 2020 · execução real na T4)

369 pacientes (293 HGG · 76 LGG), 32 fatias por caso → 9 453 fatias de treino e
2 333 de validação, **split por paciente** estratificado por grau, 30 épocas.
Métricas completas em [`results/`](results/): `metrics_sam2.json`,
`metrics_stub.json` e os dois relatórios em PDF exportados do Colab.

### Comparação controlada: só o encoder muda

O mesmo pipeline foi treinado **duas vezes**, com split, perdas, épocas e
augmentation idênticos, trocando apenas o encoder: `sam2` (Hiera pré-treinado,
congelado + LoRA, 3,16 M de parâmetros treináveis) contra `stub` (mesma
arquitetura, **pesos aleatórios**, 2,38 M treináveis). Qualquer diferença isola o
efeito do pré-treinamento.

![Comparação controlada stub × sam2](results/figures/comparacao_stub_sam2.png)

| Validação | stub (controle) | sam2 | Δ |
|---|---|---|---|
| Dice WT | 0,867 | **0,888** | +0,021 |
| Dice TC | 0,740 | **0,797** | +0,057 |
| Dice ET | 0,683 | **0,754** | +0,071 |
| **Dice médio** | 0,763 | **0,813** | **+0,050** |
| HD95 WT / TC / ET (px) | 12,66 / 9,48 / 5,60 | **9,28 / 4,49 / 3,15** | — |
| Grau: accuracy | 0,895 | 0,891 | −0,004 |
| Grau: balanced acc. | **0,855** | 0,822 | −0,033 |
| **Grau: AUC** | **0,874** | 0,821 | **−0,054** |
| Grau: ECE / Brier | 0,046 / 0,093 | **0,027** / 0,102 | — |

**Segmentação: o pré-treino vence**, e o ganho cresce nas sub-regiões difíceis
(+0,071 no tumor ativo, +0,057 no núcleo) — exatamente onde os priors de borda do
SAM 2 deveriam ajudar. O HD95 cai em todas as sub-regiões: as bordas ficam melhores,
não só a sobreposição de área.

**Graduação: o encoder aleatório venceu** em AUC (0,874 × 0,821). O resultado é
contraintuitivo o bastante para merecer investigação em vez de omissão.

### Por que o encoder aleatório "venceu" na graduação

Olhando a validação época a época do run `sam2`, a AUC de grau atinge **0,956 na
época 4** e decai enquanto o Dice ainda sobe. O checkpoint é salvo por
`dice_mean` — na época 20, quando a AUC de grau já caiu para 0,848.

![AUC de grau por época](results/figures/auc_grau_por_epoca_sam2.png)

Ou seja: **não é o encoder aleatório generalizando melhor — é seleção de
checkpoint mono-objetivo** descartando o melhor modelo de graduação. O treino agora
guarda os dois: `best.pt` (melhor Dice) e `best_grade.pt` (melhor AUC de grau, por
paciente quando o loader informa o caso). Os números desta página são **anteriores**
a essa mudança e ainda não foram refeitos na GPU. Como o run `stub` foi retomado de um checkpoint de época 27,
os dois modelos não param no mesmo ponto da curva — mais um motivo para a
comparação de graduação, isolada, não ser conclusiva.

### A geometria do tumor já carrega quase todo o sinal de grau

A partir da máscara predita são extraídos biomarcadores volumétricos, e um
classificador logístico transparente com **três** deles (`vol_ET`, `ratio_ET_TC`,
`vol_TC`) é comparado à cabeça neural:

| Run | Logístico (3 biomarcadores, CV) | Cabeça neural | Δ |
|---|---|---|---|
| stub | **0,930** | 0,874 | +0,056 |
| sam2 | **0,875** | 0,821 | +0,054 |

O baseline interpretável supera a cabeça neural **nos dois encoders**, com margem
quase igual. O volume de ET sozinho já dá AUC 0,89–0,91. É um resultado
desconfortável e reportado como tal: a decisão de grau depende muito mais da
geometria da lesão segmentada do que do que o masked-attention pooling agrega
por cima dela.

![Poder discriminativo dos biomarcadores](results/figures/biomarcadores_sam2.png)

### Segmentação em detalhe (run `sam2`)

| Sub-região | Dice | IoU | Sens | Spec | HD95 (px) |
|---|---|---|---|---|---|
| WT | 0,888 | 0,819 | 0,934 | 0,995 | 9,28 |
| TC | 0,797 | 0,726 | 0,832 | 0,998 | 4,49 |
| ET | 0,754 | 0,666 | 0,811 | 0,998 | 3,15 |
| **média** | **0,813** | | | | |

![Resultado qualitativo](results/figures/qualitativo_sam2.png)

Da esquerda para a direita: FLAIR, ground truth, predição e mapa de erro
(magenta = falso positivo, ciano = falso negativo).

### Calibração, incerteza e explicabilidade

<p align="center">
  <img src="results/figures/roc_grau_sam2.png" width="45%">
  <img src="results/figures/calibracao_sam2.png" width="45%">
</p>

ECE 0,027 e Brier 0,102 no run `sam2`: as probabilidades de grau são honestas o
suficiente para apoio à decisão — importa mais aqui do que acurácia bruta, porque
uma predição errada **e** confiante é pior que uma predição errada já incerta.

MC-Dropout com 15 passagens: 6 camadas de dropout ativas, desvio entre passagens
de 0,0011 (segmentação) e 0,0307 (grau) — incerteza baixa **com** std > 0, isto é,
confiança real do modelo e não dropout inerte.

![Incerteza](results/figures/incerteza_sam2.png)
![Explicabilidade](results/figures/explicabilidade_sam2.png)

### Ablação (6 épocas)

![Ablação](results/figures/ablacao_sam2.png)

Atenção ao escopo: as três variantes (`unet`, `stub_frozen`, `stub_lora`) usam o
encoder **stub** — a ablação isola arquitetura e adaptação LoRA, **não** o efeito
do pré-treinamento (esse papel é da comparação controlada acima). Com apenas 6
épocas a U-Net do zero ainda lidera o Dice; a ablação não deve ser lida como
veredito sobre a arquitetura final.

### Limitações declaradas

- **Métricas de graduação por fatia.** O grau é rótulo do paciente, mas o loader
  entrega fatias: a AUC acima é calculada sobre 2 333 fatias de ~73 pacientes de
  validação. Não há vazamento (o split é por paciente), mas o **n efetivo é o
  número de pacientes** e o intervalo de confiança é bem mais largo do que o
  número de fatias sugere. Use `grade_scores_by_patient()`
  (`src/metrics.py`) para reportar os dois níveis.
- **Uma execução por encoder, seed única, sem validação cruzada.** O Δ de Dice
  (+0,050) é consistente em todas as sub-regiões; o Δ de AUC (−0,054), medido uma
  única vez e com a ressalva de checkpoint acima, **não** sustenta conclusão sobre
  capacidade de generalização.
- **Procedência dos dados:** mirror de terceiros no Kaggle (`awsaf49/brats20-…`),
  com o grau real vindo de `name_mapping.csv`.
- Trabalho acadêmico sobre dataset público — **não é dispositivo médico** nem foi
  validado clinicamente.

## Arquitetura (dois estágios acoplados)

```
MRI(FLAIR,T1ce,T2) → Encoder Hiera (SAM2/MedSAM, ❄ congelado + LoRA)
                         ├─► Attention U-Net (decoder + gates, skips multi-escala) ─► máscara NCR/ED/ET
                         └─► Masked-Attention Pooling + geometria ──(guiado pela máscara)──► grau LGG×HGG
```

- **Encoder de fundação** Hiera do SAM 2, pré-treinado em >1 bilhão de máscaras →
  priors de bordas/objetidade que uma U-Net do zero não aprende.
- **Attention U-Net** (Oktay et al., 2018): usa as features **multi-escala** do
  encoder como skip-connections gateadas → bordas nítidas entre NCR/ED/ET.
- **Acoplamento seg→grau**: *masked-attention pooling* guiado pela máscara +
  **descritores geométricos** (frações de área por sub-região) → decisão de grau
  interpretável e alinhada à clínica.
- **MedSAM2** acrescenta memória-atenção entre fatias vizinhas (contexto 3D).

### Fine-tuning eficiente com LoRA (Hu et al., 2021)
Encoder **congelado**; adaptadores de baixo posto (LoRA) nas projeções de atenção.
Treinam ~1–5% dos pesos → cabe na T4 **e** preserva os priors (sem *catastrophic
forgetting*). `lora_B=0` no início ⇒ parte exatamente do encoder pré-treinado;
`merge_all_lora()` funde para inferência sem custo. `lora.pt` versiona só os
adaptadores (poucos MB).

## Estrutura

| Arquivo | Papel |
|---------|-------|
| `src/dataset.py` | BraTS: z-score **por volume**, seleção de fatias, augmentation, split estratificado, **pré-computação em shards `.npz`**, ingestão TCIA/Kaggle/CSV, `SyntheticBraTS` |
| `src/models.py` | Encoder SAM2 (+skips multi-escala), Attention U-Net, graduação guiada por máscara + geometria |
| `src/lora.py` | Injeção/merge de LoRA, checkpoint leve |
| `src/losses.py` | Dice, **Focal-Tversky**, CE/Focal, multi-tarefa (+label smoothing) |
| `src/metrics.py` | Dice/IoU/Sens/Spec/**HD95**, ROC/AUC, **ECE/Brier/reliability**, F1/confusão, **agregação por paciente** (`grade_scores_by_patient`) |
| `src/train.py` | Trainer: AMP, warmup+cosine, grad clip, acumulação, early stopping, AUC/época |
| `src/biomarkers.py` | **Biomarcadores tumorais** (volumes, razões) → classificador interpretável seg→grau |
| `src/uncertainty.py` | **MC-Dropout** (incerteza epistêmica) + **TTA** |
| `src/explain.py` | **Explicabilidade** da graduação (atenção intrínseca + saliência por oclusão) |
| `src/baseline.py` | U-Net do zero + **harness de ablação** |
| `src/viz.py` | Figuras do relatório (curvas, ROC, HD95, incerteza, calibração, biomarcadores, ablação, qualitativo) |
| `tests/` | 36 testes em CPU com NIfTI mock (`pytest tests/`) |

## Uso rápido (Colab T4)

```python
# 1) valida o pipeline SEM baixar dados (sintético)
from src.train import Trainer, TrainConfig
from src.dataset import SyntheticBraTS, SegAugmentation
from torch.utils.data import DataLoader
cfg = TrainConfig(backbone="stub", epochs=5, batch_size=16, region="tversky")
tr = DataLoader(SyntheticBraTS(160, transform=SegAugmentation()), batch_size=16, shuffle=True)
va = DataLoader(SyntheticBraTS(48), batch_size=16)
Trainer(cfg).fit(tr, va)
```

## Dados: BraTS

- 4 modalidades co-registradas (T1, T1ce, T2, FLAIR), 240×240×155.
- Rótulos `1`=NCR/NET, `2`=ED, `4`=ET → remapeados para `{0,1,2,3}` em `dataset.py`.
- Sub-regiões avaliadas: **WT** (1∪2∪4), **TC** (1∪4), **ET** (4).

### Opção A — Kaggle · BraTS2020 (recomendada, grau real)

Mirror estável `awsaf49/brats20-dataset-training-validation` (369 casos), com a
estrutura oficial `BraTS20_Training_XXX/*_flair.nii …` **e** o grau real em
`name_mapping.csv` (coluna `Grade`). Gere `kaggle.json` em **Kaggle → Account →
Create New API Token**.

```bash
!mkdir -p ~/.kaggle && cp kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
!pip install kaggle
!kaggle datasets download -d awsaf49/brats20-dataset-training-validation -p /content --unzip
```
```python
from src.dataset import build_grade_lookup_from_csv, precompute_slices, make_loaders_precomputed
root = "/content/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData"
grade_lookup = build_grade_lookup_from_csv(f"{root}/name_mapping.csv", root=root)   # grau REAL
precompute_slices(root, "/content/shards", grade_lookup=grade_lookup)               # 1x -> shards rápidos
tr, va = make_loaders_precomputed("/content/shards", batch_size=4, balance_grade=True)
```

> **Procedência:** mirror de terceiros — declare no relatório.

### Opção B — Kaggle · BraTS2018 (pastas HGG/LGG)

```python
from src.dataset import build_grade_dataset_from_folders
grade_lookup = build_grade_dataset_from_folders(
    [("/content/MICCAI_BraTS_2018_Data_Training/HGG", 1),
     ("/content/MICCAI_BraTS_2018_Data_Training/LGG", 0)],
    out_root="/content/BraTS_merged")   # grau pela pasta
```

### Opção C — TCIA (BRATS-TCGA-LGG/GBM)

Nomenclatura diferente (`t1Gd`, `GlistrBoost`), download via **Aspera Connect**.
Use `build_tcia_grade_dataset(lgg_dir, gbm_dir, out_root)` (normaliza por symlink).

## Ligando o backbone SAM2/MedSAM real

```bash
pip install "git+https://github.com/facebookresearch/segment-anything-2.git"
# baixe um checkpoint Hiera (ex.: sam2_hiera_tiny.pt)
```
```python
cfg = TrainConfig(backbone="sam2", sam2_cfg="sam2_hiera_t.yaml",
                  sam2_ckpt="checkpoints/sam2_hiera_tiny.pt",
                  freeze_encoder=True, use_lora=True, lora_r=4)
```

## Métricas relatadas ao professor

| Tarefa | Métricas |
|--------|----------|
| Segmentação | **Dice** (WT/TC/ET), IoU, Sensibilidade, Especificidade, **Hausdorff95** |
| Graduação | Accuracy, Sens/Espec, **ROC/AUC**, F1, **ECE + Brier** (calibração) |
| Ablação | Dice/AUC × parâmetros treináveis (encoder de fundação × congelado × U-Net) |
| Interpretação | Biomarcadores (AUC univariada), incerteza epistêmica, mapas de atenção |

## Entregáveis "além do básico" (seções 8–12 do notebook)

- **Ablação científica** isolando o ganho do encoder de fundação + LoRA.
- **Biomarcadores** volumétricos (ET/TC ratio etc.) como ponte interpretável
  seg→grau, com classificador logístico transparente vs. cabeça neural.
- **Incerteza** (MC-Dropout + TTA): mapas de "onde o modelo hesita" e ganho de
  Dice com TTA.
- **Explicabilidade**: atenção intrínseca da graduação + saliência por oclusão.

## Notas de rigor científico

- **Split por paciente** estratificado por grau (evita vazamento e desbalanço).
- **z-score por cérebro** (volume inteiro) — intensidade MRI não calibrada entre scanners.
- **HD95** retorna `nan` quando a máscara (pred ou GT) é vazia p/ a sub-região
  (ex.: ET ausente em LGG) — reporte a média só sobre casos válidos.
- Sem o grau OMS no subset, o rótulo de grau vira **proxy fraco** (presença de ET
  a nível de paciente) — declare no relatório. Com BraTS2020 (Opção A) o grau é **real**.

## Testes

```bash
pytest tests/ -q       # 36 testes, CPU, ~9s (NIfTI mock + sintético)
```
