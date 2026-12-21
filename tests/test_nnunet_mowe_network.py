import pytest
import torch
import torch.nn as nn

pytest.importorskip("dynamic_network_architectures")

from wavelet_moe.nnunetv2.network import PlainConvUNetMoWE


def build_network(experts=("haar", "db2", "db4"), deep_supervision=True):
    network = PlainConvUNetMoWE(
        input_channels=1,
        n_stages=5,
        features_per_stage=(16, 32, 64, 96, 96),
        conv_op=nn.Conv2d,
        kernel_sizes=((3, 3),) * 5,
        strides=((1, 1), (2, 2), (2, 2), (2, 2), (2, 2)),
        n_conv_per_stage=(2,) * 5,
        num_classes=2,
        n_conv_per_stage_decoder=(2,) * 4,
        conv_bias=True,
        norm_op=nn.InstanceNorm2d,
        norm_op_kwargs={"eps": 1e-5, "affine": True},
        nonlin=nn.LeakyReLU,
        nonlin_kwargs={"inplace": True},
        deep_supervision=deep_supervision,
        experts=experts,
    )
    network.apply(network.initialize)
    return network


@pytest.mark.parametrize("experts", [("haar",), ("haar", "db2", "db4")])
def test_plan_driven_network_shapes_and_gradients(experts):
    network = build_network(experts)
    inputs = torch.randn(2, 1, 128, 128)
    outputs = network(inputs)

    assert [tuple(output.shape) for output in outputs] == [
        (2, 2, 128, 128),
        (2, 2, 64, 64),
        (2, 2, 32, 32),
        (2, 2, 16, 16),
    ]
    sum(output.mean() for output in outputs).backward()
    assert all(parameter.grad is not None for parameter in network.parameters())


def test_eval_routing_is_deterministic():
    network = build_network().eval()
    inputs = torch.randn(1, 1, 128, 128)
    with torch.no_grad():
        first = network(inputs)[0]
        second = network(inputs)[0]
    torch.testing.assert_close(first, second, rtol=0, atol=0)


def test_rejects_non_isotropic_plan():
    with pytest.raises(NotImplementedError):
        PlainConvUNetMoWE(
            input_channels=1,
            n_stages=2,
            features_per_stage=(16, 32),
            conv_op=nn.Conv2d,
            kernel_sizes=((3, 3),) * 2,
            strides=((1, 1), (1, 2)),
            n_conv_per_stage=(2, 2),
            num_classes=2,
            n_conv_per_stage_decoder=(2,),
        )
