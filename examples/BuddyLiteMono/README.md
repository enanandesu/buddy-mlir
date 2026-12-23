# Lite-Mono Tiny on CPU

Compile the 640 × 192 [Lite-Mono](https://github.com/noahzn/Lite-Mono)
encoder and depth decoder into a native or RISC-V Linux executable. It
accepts one RGB image tensor and returns the highest-resolution sigmoid
disparity, `disp0`. The encoder applies `(x - 0.45) / 0.225` internally.
The input must already be in the range [0, 1].

## Sources and checkpoints

Start with a [Buddy build](../../README.md) with Python packages enabled.
Use a Python environment compatible with the built bindings. The following
versions work with Python 3.12 on Linux.

```sh
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install timm==0.6.13 numpy==2.1.2 Pillow==12.3.0
export MODEL="$PWD/build/lite-mono"
git clone https://github.com/noahzn/Lite-Mono.git "$MODEL/Lite-Mono"
git -C "$MODEL/Lite-Mono" checkout 4874b35df8ed4da16159ce8be8c697028b72bf76
```

Download the [Tiny 640 × 192 checkpoints](https://surfdrive.surf.nl/files/index.php/s/TFDlF3wYQy0Nhmg)
and place both files directly in `$MODEL`. The importer checks the SHA-256
digests before loading the two state dictionaries on CPU.

| File | SHA-256 |
| --- | --- |
| `encoder.pth` | `0387569b136a4f2db4dac969bc2bae57eecb84dfbaeadcee9eac6a3fd6b291cc` |
| `depth.pth` | `14d87a6f24895a3361e061c1419ed2aa2f97892f34194c8881643a3df60401e8` |

## Compile and verify

Run these commands from the Buddy source root with the model environment
active. The build uses the local checkout and checkpoints offline.

```sh
cmake -S . -B build -DBUDDY_LITE_MONO_EXAMPLES=ON \
  -DBUDDY_LITE_MONO_DIR="$MODEL" -DBUDDY_LITE_MONO_PYTHON="$(command -v python)"
ninja -C build buddy-lite-mono-run
ctest --test-dir build -V -R '^example\.buddy-lite-mono-' --no-tests=error
```

The importer instantiates all three decoder heads, loads their weights,
then selects scale zero for capture. The other heads do not feed that
output. `DynamoCompiler` captures one graph, and `GraphDriver` emits
`subgraph0.mlir` and a parameter-packed `forward.mlir`. The build lowers
TOSA to Linalg, bufferizes and inserts deallocations, then schedules
convolutions and matrix products before lowering to LLVM IR. The inner
loop traverses adjacent output channels. Keeping GELU outside reductions
avoids evaluating it once per output channel. Fused multiply-adds and
blocked convolution reductions can change FP32 rounding.

CTest checks the parameter pack against the original state dictionaries,
runs a ramp through the executable, and compares its output with the full
three-head PyTorch model. It also checks that truncated files are rejected.
Changes to the synchronized Buddy Python sources trigger a new graph import.
Keep the generated `lite-mono-config.h` in the host artifact directory.
The verifier checks the parameter order, byte count and SHA-256 against
this build record, including when checking saved outputs with `--outputs`.
To use another input, pass a little-endian FP32 NCHW NumPy array.

```sh
D=examples/BuddyLiteMono
A=build/examples/BuddyLiteMono
python - <<'PYTHON'
import numpy as np

ramp = np.linspace(0, 1, 3 * 192 * 640, dtype=np.float32)
np.save("input.npy", ramp.reshape(1, 3, 192, 640))
PYTHON
python "$D/verify.py" --model-dir "$MODEL" --artifacts "$A" \
  --input input.npy --runner build/bin/buddy-lite-mono-run
```

The verifier checks shapes, dtypes and finite values. It reports the mean
and maximum absolute errors, the location of the maximum and the failure
count. Each value must satisfy `abs(actual - ref) <= 1e-4 + 1e-3 * abs(ref)`.

## Run an image

The image path needs Python 3.11 or later, NumPy, Pillow, the executable,
`params.bin` and `manifest.json`. It runs the compiled network in a child
process. PyTorch and the original checkpoints are only used on the host
for import and verification.

```sh
IMAGE=examples/BuddyMobileNetV3/images/dog.png
python "$D/run_lite_mono.py" "$IMAGE" --runner build/bin/buddy-lite-mono-run \
  --artifacts "$A" --output-dir "$A/dog"
python "$D/verify.py" --image "$IMAGE" --model-dir "$MODEL" \
  --artifacts "$A" --outputs "$A/dog"
```

The script decodes RGB, resizes with Pillow LANCZOS, and divides the
pixel values by 255. It checks the packed weights against both the manifest
and the SHA-256 compiled into the runner before inference. It writes five
FP32 NCHW arrays. The original image dimensions below are H × W.

| File | Shape | Values |
| --- | --- | --- |
| `input.npy` | 1 × 3 × 192 × 640 | Network input |
| `disp0.npy` | 1 × 1 × 192 × 640 | Sigmoid disparity |
| `scaled_disp.npy` | 1 × 1 × 192 × 640 | `0.01 + 9.99 * disp0` |
| `depth.npy` | 1 × 1 × 192 × 640 | `1 / scaled_disp` in model units |
| `disp_resized.npy` | 1 × 1 × H × W | Bilinear interpolation of `disp0` |

Depth follows the official `disp_to_depth(disp, 0.1, 100)` convention.
It has no metric calibration. Original-resolution disparity is restored
directly from `disp0` using half-pixel coordinates (`align_corners=False`).
The sampler uses an FP32 scale and rounds each source coordinate to FP32
once. PyTorch CPU kernels that round the intermediate product separately
can produce slightly different values at sharp edges.

`pipeline_ms` measures image reading through writing the arrays, including
the checksum, tensor exchange, runner startup and weight loading.
The verifier uses torchvision's `ToTensor`, the original decoder and
depth conversion, and PyTorch interpolation. CTest exercises both the
landscape image above and the portrait image `examples/images/gil_sample.png`.

## Tensor interface

`manifest.json` lists the captured parameters in call order with shapes,
byte offsets, lengths and SHA-256 digests. Keep it with `params.bin` and
the executable from the same build. All tensors use contiguous,
little-endian FP32 storage. The raw files have no headers.
The raw runner checks file lengths. Its `--params-sha256` option prints
the digest compiled into the executable. Check it against the packed
weights before calling the raw interface.

| File | Shape | Bytes |
| --- | --- | ---: |
| `params.bin` | Flat parameter pack, see manifest | 8,587,940 |
| `input.bin` | 1 × 3 × 192 × 640 | 1,474,560 |
| `disp0.bin` | 1 × 1 × 192 × 640 | 491,520 |

```sh
python -c 'import numpy as np; np.load("input.npy", allow_pickle=False).tofile("input.bin")'
printf '%s  %s\n' "$(build/bin/buddy-lite-mono-run --params-sha256)" "$A/params.bin" | sha256sum -c - &&
  build/bin/buddy-lite-mono-run "$A/params.bin" input.bin disp0.bin --repeat 3
```

The runner prints weight loading and the first call separately. Optional
`--repeat N` measures N further network calls with the same input and
weights. Only the final result is written. The output descriptor must be
contiguous with zero offset. The caller frees the allocation after each
call.

## RISC-V Linux

Use an RV64GCV LP64D cross compiler with static C++ and C libraries.

```sh
cmake -S . -B build \
  -DBUDDY_LITE_MONO_RISCV_CXX="$(command -v riscv64-linux-gnu-g++)" \
  -DBUDDY_RISCV_VLEN=
ninja -C build buddy-lite-mono-rv64
```

An empty VLEN selects scalable RVV code. Set `-DBUDDY_RISCV_VLEN=1024`
only for cores with that exact VLEN. The fixed-width executable checks
VLEN on startup. On a heterogeneous target, keep the process on matching
cores throughout execution.

Copy `$A/buddy-lite-mono-run-rv64`, `$A/params.bin` and `input.bin`
to the target. No Python, PyTorch or MLIR runtime is needed for this call.

```sh
printf '%s  params.bin\n' "$(./buddy-lite-mono-run-rv64 --params-sha256)" | sha256sum -c - &&
  ./buddy-lite-mono-run-rv64 params.bin input.bin disp0.bin --repeat 3
```

Copy `disp0.bin` back into a directory named `results` on the host.
Check it against the same input and checkpoints.

```sh
python "$D/verify.py" --model-dir "$MODEL" --artifacts "$A" \
  --input input.npy --outputs results
```

For image inference, also copy `$D/run_lite_mono.py`, `$A/manifest.json`
and the same `dog.png` to the target. With all files in one directory, run

```sh
python3 run_lite_mono.py dog.png --runner ./buddy-lite-mono-run-rv64 \
  --artifacts . --output-dir dog
```

Bring the `dog` directory back to the host and use the image verification
command above with `--outputs dog`.

## FP32 comparison

The table gives maximum absolute errors against the full PyTorch decoder
and its postprocessing for the two CTest images. The native build used
x86-64. The RISC-V build ran on a SpacemiT K3 with VLEN 1024. The RGB
input tensors matched exactly and all output elements passed the
tolerance check. FP32 rounding can vary by target.

| Image | Target | disp0 | Scaled disparity | Depth | Resized disparity |
| --- | --- | ---: | ---: | ---: | ---: |
| dog.png | x86-64 | 5.66e-7 | 5.72e-6 | 1.79e-6 | 5.96e-7 |
| dog.png | RV64GCV | 5.96e-7 | 6.20e-6 | 1.79e-6 | 5.96e-7 |
| gil_sample.png | x86-64 | 7.15e-7 | 7.15e-6 | 5.96e-7 | 7.15e-7 |
| gil_sample.png | RV64GCV | 5.36e-7 | 5.72e-6 | 4.77e-7 | 5.96e-7 |
