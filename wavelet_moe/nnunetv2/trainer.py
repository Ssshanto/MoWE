from __future__ import annotations

import os
import pydoc
import random

import numpy as np
import torch

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

from wavelet_moe.nnunetv2.network import PlainConvUNetMoWE


def _seed_from_environment() -> None:
    value = os.environ.get("MOE_XUNET_SEED")
    if value is None:
        return
    seed = int(value)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_mowe_network(
    configuration_manager,
    num_input_channels: int,
    num_output_channels: int,
    enable_deep_supervision: bool,
    experts: tuple[str, ...],
):
    architecture = configuration_manager.network_arch_class_name
    if not architecture.endswith("PlainConvUNet"):
        raise NotImplementedError(
            f"MoWE currently targets nnU-Net PlainConvUNet plans, got {architecture}."
        )

    kwargs = dict(configuration_manager.network_arch_init_kwargs)
    for key in configuration_manager.network_arch_init_kwargs_req_import:
        if kwargs.get(key) is not None:
            kwargs[key] = pydoc.locate(kwargs[key])
            if kwargs[key] is None:
                raise ImportError(
                    f"Could not import planned architecture value for {key}."
                )

    network = PlainConvUNetMoWE(
        input_channels=num_input_channels,
        num_classes=num_output_channels,
        deep_supervision=enable_deep_supervision,
        experts=experts,
        **kwargs,
    )
    network.apply(network.initialize)
    return network


class nnUNetTrainerMoWE(nnUNetTrainer):
    @staticmethod
    def build_network_architecture(
        plans_manager,
        configuration_manager,
        num_input_channels: int,
        num_output_channels: int,
        enable_deep_supervision: bool = True,
    ):
        return _build_mowe_network(
            configuration_manager,
            num_input_channels,
            num_output_channels,
            enable_deep_supervision,
            ("haar", "db2", "db4"),
        )


class _Epochs200:
    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        device: torch.device = torch.device("cuda"),
    ):
        _seed_from_environment()
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 200


class nnUNetTrainer200(_Epochs200, nnUNetTrainer):
    pass


class nnUNetTrainerMoWE200(_Epochs200, nnUNetTrainerMoWE):
    pass
