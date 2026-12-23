# ===- run_lite_mono.py - Lite-Mono image inference --------------------===#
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
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

WIDTH, HEIGHT = 640, 192


def preprocess(path):
    with Image.open(path) as image:
        width, height = image.size
        rgb = image.convert("RGB").resize(
            (WIDTH, HEIGHT), Image.Resampling.LANCZOS
        )
    pixels = np.asarray(rgb, dtype="<f4") / np.float32(255)
    return np.ascontiguousarray(pixels.transpose(2, 0, 1)[None]), (
        height,
        width,
    )


def _axis(length, target):
    # Match the FP32 scale and round the half-pixel coordinate only once.
    scale = np.float32(length / target)
    indices = np.arange(target, dtype=np.float64)
    coord = ((indices + 0.5) * scale - 0.5).astype(np.float32)
    coord = np.maximum(coord, 0)
    left = coord.astype(np.intp)
    return (
        left,
        np.minimum(left + 1, length - 1),
        coord - left.astype(np.float32),
    )


def resize(disp, size):
    """Bilinear interpolation with align_corners=False for a single NCHW map."""
    image = disp[0, 0]
    y0, y1, dy = _axis(image.shape[0], size[0])
    x0, x1, dx = _axis(image.shape[1], size[1])
    rows = (1 - dx) * image[:, x0] + dx * image[:, x1]
    dy = dy[:, None]
    result = (1 - dy) * rows[y0] + dy * rows[y1]
    return result[None, None]


def read_disparity(path):
    if path.stat().st_size != HEIGHT * WIDTH * 4:
        raise ValueError("Unexpected disparity file length")
    disp = np.fromfile(path, dtype="<f4").reshape(1, 1, HEIGHT, WIDTH)
    if not np.isfinite(disp).all() or disp.min() < 0 or disp.max() > 1:
        raise ValueError("Expected finite sigmoid disparity in [0, 1]")
    return disp


def run(image, runner, artifacts, output_dir):
    start = time.perf_counter()
    tensor, size = preprocess(image)
    params = artifacts / "params.bin"
    manifest = json.loads((artifacts / "manifest.json").read_text())
    with params.open("rb") as stream:
        if (
            params.stat().st_size != manifest["nbytes"]
            or hashlib.file_digest(stream, "sha256").hexdigest()
            != manifest["sha256"]
        ):
            raise ValueError("Packed parameter checksum mismatch")

    expected = subprocess.check_output(
        [runner.resolve(), "--params-sha256"], text=True
    ).strip()
    if expected != manifest["sha256"]:
        raise ValueError("Packed parameters do not match the runner")

    with tempfile.TemporaryDirectory() as temp:
        source = Path(temp) / "input.bin"
        destination = Path(temp) / "disp0.bin"
        tensor.tofile(source)
        subprocess.run(
            [runner.resolve(), params, source, destination], check=True
        )
        disp = read_disparity(destination)

    # disp_to_depth(disp, 0.1, 100) operates at network resolution.
    scaled = np.float32(0.01) + np.float32(9.99) * disp
    depth = np.float32(1.0) / scaled
    resized = resize(disp, size)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "input.npy", tensor)
    np.save(output_dir / "disp0.npy", disp)
    np.save(output_dir / "scaled_disp.npy", scaled)
    np.save(output_dir / "depth.npy", depth)
    np.save(output_dir / "disp_resized.npy", resized)
    print(f"pipeline_ms={(time.perf_counter() - start) * 1000:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run Lite-Mono Tiny on an image"
    )
    parser.add_argument("image", type=Path)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.image, args.runner, args.artifacts, args.output_dir)
