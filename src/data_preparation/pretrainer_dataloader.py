import torch

from torch.utils.data import DataLoader

from configs.training import TrainingConfig
from src.utils.logger import get_logger
from src.utils.paths import DATA_DIR
from src.data_preparation.dataset import PreTrainingDataset

logger = get_logger(__name__)

PIN_MEMORY = torch.cuda.is_available()
TRAIN_NUM_WORKERS = 6 if torch.cuda.is_available() else 0
VALID_NUM_WORKERS = 2 if torch.cuda.is_available() else 0

STABLE_TRAIN_DIR = DATA_DIR / "stable/train"
STABLE_VAL_DIR = DATA_DIR / "stable/valid"

ANNEAL_TRAIN_DIR = DATA_DIR / "logic/train"
ANNEAL_VAL_DIR = DATA_DIR / "logic/valid"

TRAIN_SEED = 1558


def _loader(dataset, num_workers, batch_size):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=PIN_MEMORY,
        persistent_workers=PIN_MEMORY and num_workers > 0,
        drop_last=True,
    )


def build_dataloaders(
    seq_length=TrainingConfig.seq_length,
    batch_size=TrainingConfig.batch_size,
    train_seed=TRAIN_SEED,
):
    """Build the stable-phase and logic-phase (train, val) DataLoaders.

    Built on demand rather than at import time, so importing this module does
    not touch the filesystem or spawn worker processes, and so a resumed run
    can pass a different train_seed to avoid replaying already-seen data.

    Returns:
        (stable_loaders, logic_loaders), each a (train_loader, val_loader) tuple.
    """
    stable_train = PreTrainingDataset(
        STABLE_TRAIN_DIR, seq_length, infinite=True, seed=train_seed
    )
    stable_val = PreTrainingDataset(
        STABLE_VAL_DIR, seq_length, infinite=False, shuffle_buffer=256
    )
    logic_train = PreTrainingDataset(
        ANNEAL_TRAIN_DIR, seq_length, infinite=True, seed=train_seed
    )
    logic_val = PreTrainingDataset(
        ANNEAL_VAL_DIR, seq_length, infinite=False, shuffle_buffer=256
    )

    stable_loaders = (
        _loader(stable_train, TRAIN_NUM_WORKERS, batch_size),
        _loader(stable_val, VALID_NUM_WORKERS, batch_size),
    )
    logic_loaders = (
        _loader(logic_train, TRAIN_NUM_WORKERS, batch_size),
        _loader(logic_val, VALID_NUM_WORKERS, batch_size),
    )
    return stable_loaders, logic_loaders
