# RUN: %PYTHON %s

import torch
import torch.nn.functional as F
from buddy.compiler.frontend import DynamoCompiler
from buddy.compiler.ops import tosa
from torch._inductor.decomposition import decompositions


def check(fn, *inputs):
    compiler = DynamoCompiler(
        primary_registry=tosa.ops_registry,
        aot_autograd_decomposition=decompositions,
    )
    (graph,) = compiler.importer(fn, *inputs)
    graph.lower_to_top_level_ir()
    graph._imported_module.operation.verify()
    actual = compiler.dynamo_run()(*inputs)
    torch.testing.assert_close(actual, fn(*inputs), atol=1e-5, rtol=1e-4)


def cross_covariance(q, k):
    # Normalize each channel over tokens, including norms below epsilon.
    q = F.normalize(q.transpose(-2, -1), dim=-1)
    k = F.normalize(k.transpose(-2, -1), dim=-1)
    return q, k, q @ k.transpose(-2, -1)


def spatial(x, kernel):
    def depthwise(d):
        return F.conv2d(x, kernel, padding=d, dilation=d, groups=2)

    return (
        F.pad(x, (1, 1, 1, 1), mode="reflect"),
        depthwise(2),
        depthwise(3),
        depthwise(4),
        depthwise(6),
        F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False),
    )


torch.set_num_threads(1)
q = torch.linspace(-2, 2, 40).reshape(1, 2, 5, 4)
scale = torch.tensor([0.0, 1e-15, 3e-13, 1.0])
check(cross_covariance, q * scale, (q + 0.5) * scale.flip(0))

x = torch.zeros(1, 2, 13, 15)
x[:, 0, :, 1:8] = 1.0
x[:, 1, 6:-1, :] = -1.0
kernel = torch.linspace(-1, 1, 18).reshape(2, 1, 3, 3)
check(spatial, x, kernel)
