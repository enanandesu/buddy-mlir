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

# A sharp transition near zero exposes coordinate rounding at larger widths.
edge = np.zeros((1, 1, 192, 640), dtype=np.float32)
edge[..., 1::2] = 1
check(edge, (400, 1200))
check(edge, (71, 208))
