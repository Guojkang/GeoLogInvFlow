# GeoLogInvFlow: well-log TOC prediction with PDCN-DRCA

PyTorch implementation of **GeoLogInvFlow**. The backbone is **PDCN** (Pyramidal Depth Convolutional Network) with **DRCA** (Depth-Response Complementary Attention: DCA + LRA). The pipeline includes a source-well baseline (**SWBM**), target-well lightweight calibration (**TWCM / LRCB**), and result visualization.

## Environment

- Python 3.9+
- PyTorch 2.0+ (NVIDIA GPU recommended)
- See `requirements.txt`

Install CUDA PyTorch first, then the remaining packages:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Check GPU:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## Data

Default `DATA_PATH` in `config.py` points to `data/sample_well.csv` (synthetic demo). For real well data, copy the local config template:

```bash
copy config.local.py.example config.local.py
```

Set in `config.local.py`:

```python
DATA_PATH = r"path/to/your_well.csv"
WELL_NAME = "YourWell"
IS_SAMPLE_DATA = False
```

Required columns (or aliases):

```text
Pseudo_Depth, PE, DEN, AC, GR, R25, CNL, M2R1, TOC
```

The program splits train/val/test internally from a single CSV.

## Modules

| Abbreviation | Full name |
|------|------|
| PDCN | Pyramidal Depth Convolutional Network |
| DCA | Depth-Context Attention |
| LRA | Log-Response Attention |
| DRCA | Depth-Response Complementary Attention |
| SWBM | Source-Well Baseline Model |
| TWCM | Target-Well Calibrated Model |
| LRCB | Lightweight Residual Calibration Branch |

Relation: `Y_TWCM = Y_SWBM + DeltaY_LRCB`.

## Run

```bash
# Full pipeline
python main.py --stage all

# Stages
python main.py --stage swbm
python main.py --stage twcm
python main.py --stage toc

# Baseline: log windows -> TOC
python main.py --stage direct
```

Optional: `--device cuda` or `--device cpu`.

## Outputs

- `checkpoints/`: model weights
- `results/`: prediction CSV, metrics, and figures
  - depth profile
  - crossplot and residual plot
  - predicted-vs-actual scatter
  - heatmaps

Metrics: R², RMSE, MAE.

## Layout

```text
.
├── main.py
├── config.py
├── config.local.py.example
├── requirements.txt
├── LICENSE
├── README.md
├── data/
├── models/                 # PDCN / DRCA / SWBM / TWCM / LRCB
├── train/
├── utils/
└── visualize/
```
## Publication

The paper describing GeoLogInvFlow has been received for publication in the special column "Code & Data in Earth Science" of *Frontiers of Computer Science*. 

**DOI:** [10.1007/s11704-026-61735-y](https://doi.org/10.1007/s11704-026-61735-y)

**Please cite as:**

Wenjing Yin, Jiankang Guo, Hengxiao Li. GeoLogInvFlow: A Workflow for Continuous Data-Driven Inversion of Subsurface Properties from Geophysical Well Logs. *Frontiers of Computer Science*, 2026, DOI: 10.1007/s11704-026-61735-y













