"""slr-teacherfree measurement: python measure_tf.py <dataset> <seed> <arm>, arm in tfmr, tfar, f1mean0v2,
f1mean0v3, f1pcaerrv2.

Runs measure_h.main (harness, same scope and outputs) with the loader extended to teacher-free arms.
f1mean0v3 is the guard correction fixed in PROTOCOL.md: the raw-scale guard alternates sign per time step, so a
constant-input patch cannot cancel it to an all-zero error (which made the official frequency score 0/0 on SMD).
"""

import sys

import torch

import measure_h
from f1 import OUTPUT_GUARD, WindowLinear, build

BASE_LOADER = measure_h.load_arm


class AlternatingGuardLinear(WindowLinear):
    def __init__(self, config):
        super().__init__(config, output_guard=False)
        signs = torch.ones(1, config.seq_len, 1)
        signs[:, 1::2, :] = -1.0
        self.register_buffer("guard", OUTPUT_GUARD * signs)

    def forward(self, values):
        normalized = self.revin_layer(values, "norm").transpose(1, 2)
        return self.revin_layer(self.decoder(normalized).transpose(1, 2), "denorm") + self.guard, None, None


def load_arm(folder, arm, config):
    if arm == "f1mean0v3":
        model = AlternatingGuardLinear(config)
        state = torch.load(folder / "f1mean0.pt", map_location="cpu", weights_only=False)["state_dict"]
        model.load_state_dict(state, strict=False)
        return model
    if arm in ("tfmr", "tfar"):
        model = WindowLinear(config, output_guard=True)
        model.load_state_dict(torch.load(folder / f"{arm}.pt", map_location="cpu", weights_only=False)["state_dict"])
        return model
    if arm in ("f1mean0v2", "f1pcaerrv2"):
        file = arm.removesuffix("v2") + ".pt"
        return build(arm, config, torch.load(folder / file, map_location="cpu", weights_only=False)["state_dict"])
    return BASE_LOADER(folder, arm, config)


if __name__ == "__main__":
    measure_h.load_arm = load_arm
    measure_h.main(sys.argv[1], int(sys.argv[2]), sys.argv[3], "harness")
