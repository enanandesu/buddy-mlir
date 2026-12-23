# ===- verify.py - Verify Lite-Mono Tiny against PyTorch ----------------===#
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
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from lite_mono import (
    CHECKPOINTS,
    DISP_SHAPE,
    INPUT_SHAPE,
    LiteMonoTiny,
    config_header,
)


def verify_parameters(directory, model):
    manifest = json.loads((directory / "manifest.json").read_text())
    if (
        manifest["checkpoint_sha256"] != CHECKPOINTS
        or manifest["dtype"] != "<f4"
        or manifest["layout"] != "row-major"
        or manifest["input"]
        != {"shape": list(INPUT_SHAPE), "layout": "NCHW", "dtype": "<f4"}
        or manifest["outputs"]
        != [
            {
                "name": "disp0",
                "shape": list(DISP_SHAPE),
                "layout": "NCHW",
                "dtype": "<f4",
            }
        ]
    ):
        raise ValueError("Unexpected Lite-Mono tensor metadata")

    # The full decoder has unused parameters. Compare with the captured
    # graph's configuration to detect omitted or reordered segments.
    header = (directory / "lite-mono-config.h").read_text()
    if header != config_header(manifest):
        raise ValueError("Parameter manifest does not match the compiled graph")
    state = model.state_dict()
    digest = hashlib.sha256()
    with (directory / "params.bin").open("rb") as stream:
        for entry in manifest["parameters"]:
            name = entry["name"]
            expected = state.pop(name).contiguous().numpy()
            if (
                entry["shape"] != list(expected.shape)
                or entry["offset_bytes"] != stream.tell()
                or entry["nbytes"] != expected.nbytes
            ):
                raise ValueError(f"Invalid parameter range for {name}")
            data = stream.read(expected.nbytes)
            if (
                data != expected.tobytes()
                or hashlib.sha256(data).hexdigest() != entry["sha256"]
            ):
                raise ValueError(f"Invalid parameter data for {name}")
            digest.update(data)
        if stream.tell() != manifest["nbytes"] or stream.read(1):
            raise ValueError("Unexpected parameter file length")
    if digest.hexdigest() != manifest["sha256"]:
        raise ValueError("Packed parameter checksum mismatch")
    return manifest["sha256"]


def compare(name, actual, expected):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise ValueError(f"{name} shape or dtype mismatch")
    if not np.isfinite(expected).all() or not np.isfinite(actual).all():
        raise ValueError(f"{name} contains non-finite values")
    reference = expected.astype(np.float64)
    error = np.abs(actual - reference)
    index = np.unravel_index(error.argmax(), error.shape)
    failed = np.count_nonzero(error > 1e-4 + 1e-3 * np.abs(reference))
    print(
        f"{name} {actual.shape} max_abs={error.max():.8g} at {list(map(int, index))} "
        f"mean_abs={error.mean():.8g} failed={failed}/{error.size}"
    )
    if failed:
        raise AssertionError(f"{name} exceeds FP32 tolerances")


def run_network(runner, params, image, directory, digest):
    expected = subprocess.check_output(
        [runner.resolve(), "--params-sha256"], text=True
    ).strip()
    if digest != expected:
        raise ValueError("Packed parameters do not match the runner")
    path = directory / "input.bin"
    image.tofile(path)
    command = [runner.resolve(), params, path, directory / "disp0.bin"]
    subprocess.run(command, check=True)
    # Check both input descriptors before the MLIR entry point can run.
    short = directory / "short.bin"
    short.write_bytes(b"\0" * 4)
    for index in (1, 2):
        invalid = command.copy()
        invalid[index] = short
        result = subprocess.run(invalid, capture_output=True, text=True)
        if result.returncode != 1 or "wrong length" not in result.stderr:
            raise AssertionError("Expected a tensor length error")


def verify_image(directory, image, disp, size):
    # The official decoder imports layers from the same Lite-Mono checkout.
    from layers import disp_to_depth

    scaled, depth = disp_to_depth(disp, 0.1, 100)
    resized = torch.nn.functional.interpolate(
        disp, size=size, mode="bilinear", align_corners=False
    )
    actual = np.load(directory / "input.npy", allow_pickle=False)
    np.testing.assert_array_equal(actual, image, strict=True)
    for name, reference in (
        ("disp0", disp),
        ("scaled_disp", scaled),
        ("depth", depth),
        ("disp_resized", resized),
    ):
        data = np.load(directory / f"{name}.npy", allow_pickle=False)
        compare(name, data, reference.numpy())


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(
        description="Verify Lite-Mono against the full PyTorch decoder"
    )
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument(
        "--image", type=Path, help="Verify the complete image pipeline"
    )
    inputs.add_argument(
        "--input", type=Path, help="FP32 NCHW .npy file (default: ramp)"
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--runner", type=Path, help="Run the native executable")
    source.add_argument(
        "--outputs", type=Path, help="Check an existing output directory"
    )
    args = parser.parse_args()

    torch.set_num_threads(1)
    model = LiteMonoTiny(args.model_dir).eval()
    digest = verify_parameters(args.artifacts, model)
    if args.image:
        from PIL import Image
        from torchvision.transforms import ToTensor

        with Image.open(args.image) as original:
            size = (original.height, original.width)
            rgb = original.convert("RGB").resize(
                (640, 192), Image.Resampling.LANCZOS
            )
            image = ToTensor()(rgb)[None].numpy()
    elif args.input:
        image = np.load(args.input, allow_pickle=False)
    else:
        image = np.linspace(
            0, 1, math.prod(INPUT_SHAPE), dtype=np.float32
        ).reshape(INPUT_SHAPE)
    if image.shape != INPUT_SHAPE or image.dtype != np.dtype("<f4"):
        raise ValueError("Expected a 1x3x192x640 FP32 input")
    disp = model(torch.from_numpy(image))
    with tempfile.TemporaryDirectory() as temp:
        directory = args.outputs or Path(temp)
        if args.image:
            if args.runner:
                from run_lite_mono import run

                run(args.image, args.runner, args.artifacts, directory)
            verify_image(directory, image, disp, size)
            return
        if args.runner:
            run_network(
                args.runner,
                args.artifacts / "params.bin",
                image,
                directory,
                digest,
            )
        path = directory / "disp0.bin"
        if path.stat().st_size != disp.numel() * disp.element_size():
            raise ValueError("Unexpected disparity file length")
        actual = np.fromfile(path, dtype="<f4").reshape(DISP_SHAPE)
        compare("disp0", actual, disp.numpy())


if __name__ == "__main__":
    main()
