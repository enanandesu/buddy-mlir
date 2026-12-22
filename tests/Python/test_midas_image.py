# RUN: %PYTHON -B %s
#
# Check half-pixel coordinates, clamped borders and cubic overshoot.
# The numerical tests need neither OpenCV nor the model checkpoint.

import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import interpolate

sys.path.insert(
    0, str(Path(os.environ["BUDDY_SRC_ROOT"]) / "examples" / "BuddyMiDaS")
)
from run_midas import resize  # noqa: E402


def check(depth, size):
    # Use a wider oracle to avoid depending on the CPU's FMA contraction.
    reference = interpolate(
        depth.double()[None, None],
        size=size,
        mode="bicubic",
        align_corners=False,
    )[0, 0].float()
    actual = resize(depth.numpy(), size, opencv=False)
    torch.testing.assert_close(
        torch.from_numpy(actual), reference, atol=1e-5, rtol=1e-4
    )


ramp = torch.arange(6, dtype=torch.float32).reshape(2, 3)
check(ramp, (5, 7))
check(ramp.T, (7, 5))
check(ramp, (1, 1))
check(ramp, (2, 3))

# The small negative lobe next to a sharp step is sensitive to rounding
# in the outer cubic coefficient. Preserve it in the relative depth map.
step = torch.tensor([[256.0, 256.0, 0.0, 0.0]])
check(step, (1, 19))
check(step.T, (19, 1))

# The RGB transform uses the same coordinates with double precision
# pixels. A single source pixel must be replicated on both axes.
pixel = np.array([[[0.125, 0.5, 1.0]]])
rgb = resize(pixel, (5, 7), opencv=True)
np.testing.assert_allclose(
    rgb, np.broadcast_to(pixel, (5, 7, 3)), atol=1e-5, rtol=1e-4
)
