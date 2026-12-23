# ===- lite_mono.py - Load Lite-Mono Tiny on CPU ------------------------===#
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

import hashlib
import json
import sys

import torch
from torch import nn

INPUT_SHAPE = (1, 3, 192, 640)
DISP_SHAPE = (1, 1, 192, 640)
CHECKPOINTS = {
    "encoder.pth": "0387569b136a4f2db4dac969bc2bae57eecb84dfbaeadcee9eac6a3fd6b291cc",
    "depth.pth": "14d87a6f24895a3361e061c1419ed2aa2f97892f34194c8881643a3df60401e8",
}


def config_header(manifest):
    """Bind the runner to the ordered parameter pack of this graph."""
    entries = json.dumps(manifest["parameters"], sort_keys=True).encode()
    height, width = INPUT_SHAPE[-2:]
    return (
        f"// Parameter metadata SHA-256 {hashlib.sha256(entries).hexdigest()}\n"
        f'constexpr char PARAMETER_SHA256[] = "{manifest["sha256"]}";\n'
        f"constexpr int64_t PARAMETER_COUNT = {manifest['nbytes'] // 4};\n"
        f"constexpr int64_t HEIGHT = {height}, WIDTH = {width};\n"
    )


def load_weights(module, path):
    with path.open("rb") as stream:
        if (
            hashlib.file_digest(stream, "sha256").hexdigest()
            != CHECKPOINTS[path.name]
        ):
            raise ValueError(f"Unexpected SHA-256 for {path.name}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    # The checkpoints also contain profiling counters and training metadata.
    # Require every parameter and buffer of the official model.
    module.load_state_dict({key: state[key] for key in module.state_dict()})


class LiteMonoTiny(nn.Module):
    """Expose the highest-resolution sigmoid disparity from Lite-Mono Tiny."""

    def __init__(self, directory):
        super().__init__()
        sys.path.insert(0, str(directory / "Lite-Mono"))
        try:
            from networks import DepthDecoder, LiteMono
        finally:
            sys.path.pop(0)

        height, width = INPUT_SHAPE[-2:]
        self.encoder = LiteMono(
            model="lite-mono-tiny", height=height, width=width
        )
        self.depth = DepthDecoder(self.encoder.num_ch_enc, scales=range(3))
        load_weights(self.encoder, directory / "encoder.pth")
        load_weights(self.depth, directory / "depth.pth")

    def forward(self, image):
        return self.depth(self.encoder(image))["disp", 0]
