"""Train the official-config CATCH on SMD for one seed and save it; no test scoring here: python smd_train.py <seed>."""

import sys

import torch

from f2 import train_original
from gate import ROOT, save_json


def main(seed, reclaim=False):
    """reclaim=True (optional '--reclaim'): an earlier run left only TRAIN_CLAIM (stopped 2026-11-17 before saving);
    keep that file untouched and claim with TRAIN_CLAIM2 instead. Default behaviour is unchanged."""
    folder = ROOT / "runs" / "SMD" / f"seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    claim = "TRAIN_CLAIM2" if reclaim else "TRAIN_CLAIM"
    if (folder / "original.pt").exists() or (folder / claim).exists():
        raise FileExistsError(folder)
    (folder / claim).write_text(torch.cuda.get_device_name(0))
    torch.set_num_threads(1)
    record = train_original("SMD", seed, folder)
    save_json(folder / "TRAIN.json", record)
    print("SMD_TRAINED", seed, record, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), reclaim="--reclaim" in sys.argv[2:])
