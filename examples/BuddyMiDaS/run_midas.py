# ===- run_midas.py - Image inference with MiDaS v2.1 Small -------------===#
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# ===--------------------------------------------------------------------===#

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np


def _resize_axis(image, size, axis, *, opencv):
    """Apply the four cubic taps at each half-pixel source coordinate."""
    src = np.moveaxis(image, axis, 0)
    scale = len(src) / size
    if not opencv:
        # PyTorch uses an FP32 scale. Round the half-pixel mapping once.
        scale = float(np.float32(scale))
    pos = ((np.arange(size, dtype=np.float64) + 0.5) * scale - 0.5).astype(
        np.float32
    )
    base = np.floor(pos)
    t = (pos - base).reshape((size,) + (1,) * (src.ndim - 1))
    base = base.astype(np.intp)

    # Both kernels use a = -0.75. OpenCV computes the fourth weight by
    # subtraction. PyTorch evaluates the symmetric polynomial and uses
    # fused multiply-adds. Use a wider intermediate for a single FP32
    # rounding, including on targets without a NumPy FMA operation.
    def mul_add(a, b, c):
        if opencv:
            return a * b + c
        return (np.multiply(a, b, dtype=np.float64) + c).astype(np.float32)

    def inner(x):
        return mul_add(1.25, x, -2.25) * x * x + 1

    def outer(x):
        return mul_add(mul_add(-0.75, x, 3.75), x, -6) * x + 3

    def sample(offset):
        return src[np.clip(base + offset, 0, len(src) - 1)]

    left, center, right = outer(1 + t), inner(t), inner(1 - t)
    last = 1 - left - center - right if opencv else outer(1 + (1 - t))
    result = mul_add(left, sample(-1), center * sample(0))
    result = mul_add(right, sample(1), result)
    result = mul_add(last, sample(2), result)
    return np.moveaxis(result, 0, axis)


def resize(image, shape, *, opencv):
    """Resize RGB pixels for OpenCV preprocessing or FP32 depth for PyTorch."""
    height, width = shape
    rows = _resize_axis(image, width, 1, opencv=opencv)
    return _resize_axis(rows, height, 0, opencv=opencv)


def preprocess(path):
    import cv2

    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Cannot decode {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) / 255.0
    # MiDaS keeps the image in double precision until after normalization.
    image = resize(rgb, (256, 256), opencv=True)
    image = (image - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    return np.ascontiguousarray(
        image.transpose(2, 0, 1)[None], dtype="<f4"
    ), rgb.shape[:2]


def run(image, runner, artifacts, directory, features=False):
    start = perf_counter()
    normalized, shape = preprocess(image)
    manifest = json.loads((artifacts / "manifest.json").read_text())
    params = artifacts / "params.bin"
    with params.open("rb") as stream:
        if (
            hashlib.file_digest(stream, "sha256").hexdigest()
            != manifest["sha256"]
        ):
            raise ValueError("Packed parameters checksum mismatch")

    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "input.bin"
    normalized.tofile(path)
    command = [runner.resolve(), params, path, directory]
    if features:
        command.append("--features")
    subprocess.run(command, check=True)

    raw = directory / "inverse_depth.bin"
    if raw.stat().st_size != 256 * 256 * 4:
        raise ValueError("Unexpected inverse depth length")
    depth = np.fromfile(raw, dtype="<f4").reshape(256, 256)
    # Downsampling may leave some network pixels outside the sampled region.
    if not np.isfinite(depth).all():
        raise ValueError("Non-finite network output")
    restored = resize(depth, shape, opencv=False)
    if not np.isfinite(restored).all():
        raise ValueError("Non-finite inverse depth")
    np.save(directory / "restored.npy", restored, allow_pickle=False)
    print(f"pipeline_ms={(perf_counter() - start) * 1000:.3f}")


if __name__ == "__main__":
    import cv2

    parser = argparse.ArgumentParser(
        description="Predict relative inverse depth with MiDaS Small"
    )
    parser.add_argument("image", type=Path)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument(
        "--artifacts",
        type=Path,
        required=True,
        help="Directory with params.bin and manifest.json",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--features",
        action="store_true",
        help="Save the encoder and fusion tensors",
    )
    args = parser.parse_args()
    cv2.setNumThreads(1)
    run(args.image, args.runner, args.artifacts, args.output_dir, args.features)
