# RUN: %PYTHON %s

import torch
from buddy.compiler.frontend import DynamoCompiler
from buddy.compiler.ops import tosa
from torch._inductor.decomposition import decompositions


def split_channels(x):
    even = x[..., ::2]
    odd = x[..., 1::2]
    # Interleaving the slices must recover the original channel count.
    channels = torch.stack((even.sin(), odd.cos()), dim=-1).flatten(-2)
    return channels, x[:, -6:-1:3, :] + 1, x[..., 2:9:3] * 2


x = torch.linspace(-2, 2, 2 * 7 * 10).reshape(2, 7, 10)
compiler = DynamoCompiler(
    primary_registry=tosa.ops_registry,
    aot_autograd_decomposition=decompositions,
)
(graph,) = compiler.importer(split_channels, x)
graph.lower_to_top_level_ir()
graph._imported_module.operation.verify()
actual = compiler.dynamo_run()(x)
torch.testing.assert_close(actual, split_channels(x), atol=1e-5, rtol=1e-4)
