"""
GeoLogInvFlow configuration for well-log TOC prediction (PDCN-DRCA).

Task: well logs -> total organic carbon (TOC)
Framework: PyTorch

Modules:
  PDCN  - Pyramidal Depth Convolutional Network
  DCA   - Depth-Context Attention
  LRA   - Log-Response Attention
  DRCA  - Depth-Response Complementary Attention
  SWBM  - Source-Well Baseline Model
  TWCM  - Target-Well Calibrated Model
  LRCB  - Lightweight Residual Calibration Branch
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "sample_well.csv"
IS_SAMPLE_DATA = True  # set False in config.local.py when using real well data
CHECKPOINT_DIR = ROOT / "checkpoints"
RESULT_DIR = ROOT / "results"

# ---------------------------------------------------------------------------
# Well-log features
# SWBM input: lithology / background logs
# SWBM output: organic-sensitive response logs
# ---------------------------------------------------------------------------
DEPTH_COL = "Pseudo_Depth"
WELL_ID_COL = None  # split a single well into pseudo-wells by depth if None
WELL_NAME = "SampleWell"

N_PSEUDO_WELLS = 5
TRAIN_WELL_RATIO = 0.6

SWBM_INPUT_FEATURES = ["GR", "DEN", "PE"]
SWBM_OUTPUT_FEATURES = ["AC", "CNL", "R25", "M2R1"]
ALL_LOG_FEATURES = ["PE", "DEN", "AC", "GR", "R25", "CNL", "M2R1"]
TARGET = "TOC"

# Canonical name -> accepted aliases
CURVE_ALIASES = {
    "R25": ["RS", "RT", "LLD", "ILD"],
    "Pseudo_Depth": ["Depth", "DEPTH", "DEPT", "depth"],
    "TOC": ["toc", "Toc"],
}

LOW_TOC_QUANTILE = 0.20

# ---------------------------------------------------------------------------
# Sliding windows along depth
# ---------------------------------------------------------------------------
SWBM_SEQ_LEN = 16
SWBM_STRIDE = SWBM_SEQ_LEN // 2
TOC_SEQ_LEN = 25
TOC_STRIDE = 1

# ---------------------------------------------------------------------------
# Model hyperparameters
# ---------------------------------------------------------------------------
SWBM_PDCN = {
    "num_branches": 2,
    "hidden_channels": 32,
    "kernel_size": 3,
    "dropout": 0.2,
}

TOC_PDCN = {
    "num_branches": 3,
    "hidden_channels": 32,
    "kernel_size": 3,
    "dropout": 0.2,
}

LRCB = {
    "hidden_dim": 32,
    "dropout": 0.1,
}

TRIGGER = {
    "window": 5,
    "residual_threshold": 0.03,
    "consecutive_blocks": 3,
}

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
DEVICE = "cuda"
SEED = 42
NUM_WORKERS = 4

SWBM_TRAIN = {
    "batch_size": 256,
    "epochs": 100,
    "lr": 5e-3,
    "weight_decay": 1e-5,
    "val_ratio": 0.30,
}

TWCM_TRAIN = {
    "batch_size": 64,
    "epochs": 50,
    "lr": 5e-4,
    "weight_decay": 1e-5,
}

TOC_TRAIN = {
    "batch_size": 128,
    "epochs": 100,
    "lr": 5e-3,
    "finetune_lr": 5e-4,
    "weight_decay": 1e-5,
    "val_ratio": 0.20,
}

ATTENTION = {
    "reduction": 4,
}

# Metrics: R2, RMSE, MAE
# Figures: toc_depth_profile / crossplot_residual / fit_scatter / heatmap


def _apply_local_overrides():
    """Load config.local.py and override uppercase variables if present."""
    local = ROOT / "config.local.py"
    if not local.exists():
        return
    import importlib.util

    spec = importlib.util.spec_from_file_location("config_local", local)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    g = globals()
    for key in dir(mod):
        if key.isupper():
            g[key] = getattr(mod, key)


_apply_local_overrides()
