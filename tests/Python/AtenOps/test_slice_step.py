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


def bounds(x):
    return (
        x[:, 10::2],
        x[:, 20::3],
        x[:, 4:1:2],
        torch.ops.aten.slice.Tensor(x, 1, 3),
    )


def products(x):
    a = x[:4, :8]
    return a @ x[:, 1:65], a @ x[:, 1::2]


def check(fn, x):
    compiler = DynamoCompiler(
        primary_registry=tosa.ops_registry,
        aot_autograd_decomposition=decompositions,
    )
    (graph,) = compiler.importer(fn, x)
    graph.lower_to_top_level_ir()
    graph._imported_module.operation.verify()
    actual = compiler.dynamo_run()(x)
    torch.testing.assert_close(actual, fn(x), atol=1e-5, rtol=1e-4)


check(split_channels, torch.linspace(-2, 2, 2 * 7 * 10).reshape(2, 7, 10))
check(bounds, torch.arange(40, dtype=torch.float32).reshape(4, 10))
check(products, torch.arange(1024, dtype=torch.float32).reshape(8, 128))
