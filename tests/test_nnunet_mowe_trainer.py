from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("nnunetv2")

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from wavelet_moe.nnunetv2.trainer import nnUNetTrainerMoWE


def configuration():
    return SimpleNamespace(
        network_arch_class_name=(
            "dynamic_network_architectures.architectures.unet.PlainConvUNet"
        ),
        network_arch_init_kwargs={
            "n_stages": 4,
            "features_per_stage": [16, 32, 64, 64],
            "conv_op": "torch.nn.modules.conv.Conv2d",
            "kernel_sizes": [[3, 3]] * 4,
            "strides": [[1, 1], [2, 2], [2, 2], [2, 2]],
            "n_conv_per_stage": [2] * 4,
            "n_conv_per_stage_decoder": [2] * 3,
            "conv_bias": True,
            "norm_op": "torch.nn.modules.instancenorm.InstanceNorm2d",
            "norm_op_kwargs": {"eps": 1e-5, "affine": True},
            "dropout_op": None,
            "dropout_op_kwargs": None,
            "nonlin": "torch.nn.LeakyReLU",
            "nonlin_kwargs": {"inplace": True},
        },
        network_arch_init_kwargs_req_import=[
            "conv_op",
            "norm_op",
            "dropout_op",
            "nonlin",
        ],
    )


def test_external_trainer_builds_deep_supervision_network():
    network = nnUNetTrainerMoWE.build_network_architecture(
        None, configuration(), 1, 2, enable_deep_supervision=True
    )
    outputs = network(torch.randn(2, 1, 64, 64))
    assert len(outputs) == 3
    assert len(network.encoder.downs[0].experts) == 3


def test_custom_trainers_only_override_architecture():
    trainer = nnUNetTrainerMoWE
    assert trainer.train_step is nnUNetTrainer.train_step
    assert trainer._build_loss is nnUNetTrainer._build_loss
    assert trainer.configure_optimizers is nnUNetTrainer.configure_optimizers
