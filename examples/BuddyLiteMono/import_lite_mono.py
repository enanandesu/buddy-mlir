# ===- import_lite_mono.py - Import Lite-Mono Tiny ----------------------===#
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
from pathlib import Path

import numpy as np
import torch
from buddy.compiler.frontend import DynamoCompiler
from buddy.compiler.graph import GraphDriver
from buddy.compiler.graph.transform import simply_fuse
from buddy.compiler.ops import tosa
from buddy_mlir import ir
from lite_mono import CHECKPOINTS, DISP_SHAPE, INPUT_SHAPE, LiteMonoTiny
from torch._inductor.decomposition import decompositions


def pack(path, model, params):
    names = {v.data_ptr(): k for k, v in model.state_dict().items()}
    entries = []
    digest = hashlib.sha256()
    with path.open("wb") as stream:
        for param in params:
            data = param.detach().contiguous().numpy()
            if data.dtype != np.dtype("<f4"):
                raise TypeError("Expected little-endian FP32 parameters")
            entries.append(
                {
                    "name": names[param.data_ptr()],
                    "shape": list(data.shape),
                    "offset_bytes": stream.tell(),
                    "nbytes": data.nbytes,
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
            )
            digest.update(data)
            data.tofile(stream)
    return {
        "checkpoint_sha256": CHECKPOINTS,
        "parameters": entries,
        "dtype": "<f4",
        "layout": "row-major",
        "nbytes": path.stat().st_size,
        "sha256": digest.hexdigest(),
        "input": {"shape": INPUT_SHAPE, "layout": "NCHW", "dtype": "<f4"},
        "outputs": [
            {
                "name": "disp0",
                "shape": DISP_SHAPE,
                "layout": "NCHW",
                "dtype": "<f4",
            }
        ],
    }


def check_signature(module, count):
    """Check the generated MemRef ABI before compiling the C++ caller."""
    (entry,) = (
        op for op in module.body.operations if op.name.value == "forward"
    )
    params, image = entry.type.inputs
    (disp,) = entry.type.results
    for ty, shape in (
        (params, (count,)),
        (image, INPUT_SHAPE),
        (disp, DISP_SHAPE),
    ):
        memref = ir.MemRefType(ty)
        if tuple(memref.shape) != shape or not isinstance(
            memref.element_type, ir.F32Type
        ):
            raise ValueError(f"Unexpected forward signature: {entry.type}")


@torch.no_grad()
def export(model, directory):
    directory.mkdir(parents=True, exist_ok=True)
    # The decoder stores all scales on the module. Disable only the two
    # auxiliary heads so Dynamo does not export them as additional results.
    model.depth.scales = (0,)
    compiler = DynamoCompiler(
        primary_registry=tosa.ops_registry,
        aot_autograd_decomposition=decompositions,
    )
    (graph,) = compiler.importer(model, torch.zeros(INPUT_SHAPE))
    graph.fuse_ops([simply_fuse])
    driver = GraphDriver(graph)
    (subgraph,) = driver.subgraphs
    subgraph.lower_to_top_level_ir()
    module = subgraph._imported_module
    module.operation.verify()
    entry = driver.construct_main_graph(do_param_pack=True)
    entry.operation.verify()

    manifest = pack(
        directory / "params.bin", model, compiler.imported_params[graph]
    )
    count = manifest["nbytes"] // 4
    check_signature(entry, count)
    (directory / "subgraph0.mlir").write_text(str(module))
    (directory / "forward.mlir").write_text(str(entry))
    (directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    height, width = INPUT_SHAPE[-2:]
    (directory / "lite-mono-config.h").write_text(
        f"constexpr int64_t PARAMETER_COUNT = {count};\n"
        f"constexpr int64_t HEIGHT = {height}, WIDTH = {width};\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Import Lite-Mono Tiny")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    export(LiteMonoTiny(args.model_dir).eval(), args.output_dir)
