# RUN: %PYTHON %s

import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import interpolate

sys.path.insert(
    0, str(Path(os.environ["BUDDY_SRC_ROOT"]) / "examples" / "BuddyLiteMono")
)
from run_lite_mono import resize  # noqa: E402


def check(image, size):
    expected = interpolate(
        torch.from_numpy(image), size=size, mode="bilinear", align_corners=False
    )
    actual = torch.from_numpy(resize(image, size))
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)


ramp = np.arange(6, dtype=np.float32).reshape(1, 1, 2, 3)
for size in [(5, 7), (1, 7), (5, 1), (1, 1), (2, 3)]:
    check(ramp, size)

edge = np.zeros((1, 1, 192, 640), dtype=np.float32)
edge[..., 1::2] = 1
check(edge, (400, 1200))

size = (71, 208)
ramp = np.linspace(0, 1, edge.size, dtype=np.float32).reshape(edge.shape)
check(ramp, size)

# PyTorch CPU kernels can round the multiply and subtract separately.
# For alternating columns the linear interpolant is a triangle wave. Evaluate
# it at the half-pixel coordinates rounded once after applying the FP32 scale.
scale = float(np.float32(edge.shape[-1] / size[1]))
x = torch.tensor(
    [(i + 0.5) * scale - 0.5 for i in range(size[1])], dtype=torch.float32
)
wave = 1 - (x.remainder(2) - 1).abs()
expected = wave.expand(1, 1, *size)
for image, reference in (
    (edge, expected),
    (edge.swapaxes(-1, -2), expected.transpose(-1, -2)),
):
    actual = torch.from_numpy(resize(image, reference.shape[-2:]))
    torch.testing.assert_close(actual, reference, atol=1e-5, rtol=1e-4)
