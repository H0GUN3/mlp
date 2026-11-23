from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent / "catch_architecture_cause_20261022"
sys.path.insert(0, str(PRIOR))
sys.path.insert(0, str(ROOT.parent / "catch_calit2_transfer_20261022"))

from common import (
    BASE, EFF, FrozenRuntime, apply_fusion, assess, assert_replay, collect,
    detect, load_learner, np, original, release, released, restore_rng, torch,
)
from optimized import AggregationCriterion
from ts_benchmark.baselines.catch.layers.cross_channel_Transformer import c_Attention
