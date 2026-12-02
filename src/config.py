"""Paths and global settings. Imported by every notebook."""
from pathlib import Path


class Config:
    ROOT    = Path(__file__).resolve().parent.parent           # project folder
    DATA    = ROOT / "Dataset"
    ESC     = DATA / "3 - ESC50 Dataset/ESC-50-master/ESC-50-master"  # use audio/ + meta/esc50.csv ONLY (ignore ESC50_SPLIT/)
    LS_DEV  = DATA / "2 - LibriSpeech/dev-clean/LibriSpeech/dev-clean"
    LS_TEST = DATA / "2 - LibriSpeech/test-clean/LibriSpeech/test-clean"
    MUSAN   = DATA / "1 - Musan Speech"                        # test only (Step 17) - do not touch before freeze

    SPLITS  = ROOT / "splits"                                  # small CSVs, committed to Git
    STATS   = ROOT / "stats"                                   # small JSONs (feature normalisation, ...), committed
    OUT     = Path(r"C:\nnproj_outputs")                       # features, checkpoints, results (outside OneDrive)

    SR       = 16000
    CLIP_S   = 5.0
    TARGETS  = ["door_wood_knock", "crying_baby", "clock_alarm"]
    FOLD_PARTITION = {1: "train", 2: "train", 3: "train", 4: "val", 5: "test"}
    SEED     = 2026
    RUN_TEST = False   # set True ONCE, after thresholds + ANALYSIS_PLAN.md are committed


def seed_everything(seed: int = Config.SEED) -> None:
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
