from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
from dynamic_network_architectures.architectures.abstract_arch import (
    AbstractDynamicNetworkArchitectures,
)
from dynamic_network_architectures.building_blocks.helper import (
    convert_conv_op_to_dim,
    maybe_convert_scalar_to_list,
)
from dynamic_network_architectures.building_blocks.simple_conv_blocks import (
    StackedConvBlocks,
)
from dynamic_network_architectures.initialization.weight_init import InitWeights_He

from wavelet_moe.nnunetv2.transitions import MoWEDown, MoWEUp


def _as_stage_list(value, count: int):
    return list(value) if isinstance(value, (tuple, list)) else [value] * count


class MoWEPlainConvEncoder(nn.Module):
    def __init__(
        self,
        input_channels: int,
        n_stages: int,
        features_per_stage,
        conv_op,
        kernel_sizes,
        strides,
        n_conv_per_stage,
        conv_bias: bool,
        norm_op,
        norm_op_kwargs,
        dropout_op,
        dropout_op_kwargs,
        nonlin,
        nonlin_kwargs,
        experts: tuple[str, ...],
        context_reduction: int,
        context_scale: float,
        temperature: float,
        nonlin_first: bool = False,
    ):
        super().__init__()
        if conv_op is not nn.Conv2d:
            raise NotImplementedError("MoWE nnU-Net currently supports 2D plans only.")

        features_per_stage = _as_stage_list(features_per_stage, n_stages)
        kernel_sizes = _as_stage_list(kernel_sizes, n_stages)
        strides = [
            tuple(maybe_convert_scalar_to_list(conv_op, value))
            for value in _as_stage_list(strides, n_stages)
        ]
        n_conv_per_stage = _as_stage_list(n_conv_per_stage, n_stages)
        if strides[0] != (1, 1) or any(stride != (2, 2) for stride in strides[1:]):
            raise NotImplementedError(
                f"MoWE requires an isotropic 2D plan with strides [1,1]/[2,2], got {strides}."
            )

        stages = []
        downs = []
        stage_input_channels = int(input_channels)
        for stage in range(n_stages):
            if stage:
                downs.append(
                    MoWEDown(
                        stage_input_channels,
                        experts,
                        context_reduction=context_reduction,
                        context_scale=context_scale,
                        temperature=temperature,
                    )
                )
            stages.append(
                StackedConvBlocks(
                    n_conv_per_stage[stage],
                    conv_op,
                    stage_input_channels,
                    features_per_stage[stage],
                    kernel_sizes[stage],
                    1,
                    conv_bias,
                    norm_op,
                    norm_op_kwargs,
                    dropout_op,
                    dropout_op_kwargs,
                    nonlin,
                    nonlin_kwargs,
                    nonlin_first,
                )
            )
            stage_input_channels = features_per_stage[stage]

        self.stages = nn.ModuleList(stages)
        self.downs = nn.ModuleList(downs)
        self.output_channels = features_per_stage
        self.strides = strides
        self.conv_op = conv_op
        self.norm_op = norm_op
        self.norm_op_kwargs = norm_op_kwargs
        self.dropout_op = dropout_op
        self.dropout_op_kwargs = dropout_op_kwargs
        self.nonlin = nonlin
        self.nonlin_kwargs = nonlin_kwargs
        self.conv_bias = conv_bias
        self.kernel_sizes = kernel_sizes

    def forward(self, x: torch.Tensor):
        skips = []
        caches = []
        x = self.stages[0](x)
        skips.append(x)
        for index, down in enumerate(self.downs, start=1):
            x, cache = down(x)
            caches.append(cache)
            x = self.stages[index](x)
            skips.append(x)
        return skips, caches

    def compute_conv_feature_map_size(self, input_size: Sequence[int]):
        output = np.int64(0)
        spatial = list(input_size)
        output += self.stages[0].compute_conv_feature_map_size(spatial)
        for index, down in enumerate(self.downs, start=1):
            spatial = [value // 2 for value in spatial]
            expert_maps = 4 * len(down.experts) * down.channels
            output += np.prod([expert_maps, *spatial], dtype=np.int64)
            output += self.stages[index].compute_conv_feature_map_size(spatial)
        return output


class MoWEUNetDecoder(nn.Module):
    def __init__(
        self,
        encoder: MoWEPlainConvEncoder,
        num_classes: int,
        n_conv_per_stage,
        deep_supervision: bool,
        experts: tuple[str, ...],
        nonlin_first: bool = False,
    ):
        super().__init__()
        self.encoder = encoder
        self.num_classes = int(num_classes)
        self.deep_supervision = bool(deep_supervision)
        stage_count = len(encoder.output_channels)
        n_conv_per_stage = _as_stage_list(n_conv_per_stage, stage_count - 1)

        projections = []
        ups = []
        stages = []
        seg_layers = []
        for stage in range(1, stage_count):
            below = encoder.output_channels[-stage]
            skip = encoder.output_channels[-(stage + 1)]
            projections.append(encoder.conv_op(below, skip, 1, bias=encoder.conv_bias))
            ups.append(MoWEUp(skip, experts))
            stages.append(
                StackedConvBlocks(
                    n_conv_per_stage[stage - 1],
                    encoder.conv_op,
                    2 * skip,
                    skip,
                    encoder.kernel_sizes[-(stage + 1)],
                    1,
                    encoder.conv_bias,
                    encoder.norm_op,
                    encoder.norm_op_kwargs,
                    encoder.dropout_op,
                    encoder.dropout_op_kwargs,
                    encoder.nonlin,
                    encoder.nonlin_kwargs,
                    nonlin_first,
                )
            )
            seg_layers.append(encoder.conv_op(skip, num_classes, 1, bias=True))

        self.projections = nn.ModuleList(projections)
        self.ups = nn.ModuleList(ups)
        self.stages = nn.ModuleList(stages)
        self.seg_layers = nn.ModuleList(seg_layers)

    def forward(self, skips, caches):
        x = skips[-1]
        outputs = []
        for stage in range(len(self.stages)):
            x = self.projections[stage](x)
            x = self.ups[stage](x, caches[-(stage + 1)])
            x = torch.cat((x, skips[-(stage + 2)]), dim=1)
            x = self.stages[stage](x)
            if self.deep_supervision or stage == len(self.stages) - 1:
                outputs.append(self.seg_layers[stage](x))
        outputs.reverse()
        return outputs if self.deep_supervision else outputs[0]

    def compute_conv_feature_map_size(self, input_size: Sequence[int]):
        skip_sizes = []
        spatial = list(input_size)
        for stride in self.encoder.strides[:-1]:
            spatial = [value // factor for value, factor in zip(spatial, stride)]
            skip_sizes.append(spatial)

        output = np.int64(0)
        for stage, spatial in enumerate(reversed(skip_sizes)):
            skip_channels = self.encoder.output_channels[-(stage + 2)]
            output += np.prod([skip_channels, *spatial], dtype=np.int64)
            output += (
                4
                * len(self.ups[stage].experts)
                * np.prod([skip_channels, *spatial], dtype=np.int64)
            )
            output += self.stages[stage].compute_conv_feature_map_size(spatial)
            if self.deep_supervision or stage == len(self.stages) - 1:
                output += np.prod([self.num_classes, *spatial], dtype=np.int64)
        return output


class PlainConvUNetMoWE(AbstractDynamicNetworkArchitectures):
    def __init__(
        self,
        input_channels: int,
        n_stages: int,
        features_per_stage,
        conv_op,
        kernel_sizes,
        strides,
        n_conv_per_stage,
        num_classes: int,
        n_conv_per_stage_decoder,
        conv_bias: bool = False,
        norm_op=None,
        norm_op_kwargs: dict | None = None,
        dropout_op=None,
        dropout_op_kwargs: dict | None = None,
        nonlin=None,
        nonlin_kwargs: dict | None = None,
        deep_supervision: bool = False,
        nonlin_first: bool = False,
        experts: tuple[str, ...] = ("haar", "db2", "db4"),
        context_reduction: int = 8,
        context_scale: float = 0.5,
        temperature: float = 1.0,
    ):
        super().__init__()
        self.encoder = MoWEPlainConvEncoder(
            input_channels,
            n_stages,
            features_per_stage,
            conv_op,
            kernel_sizes,
            strides,
            n_conv_per_stage,
            conv_bias,
            norm_op,
            norm_op_kwargs or {},
            dropout_op,
            dropout_op_kwargs,
            nonlin,
            nonlin_kwargs or {},
            tuple(experts),
            context_reduction,
            context_scale,
            temperature,
            nonlin_first,
        )
        self.decoder = MoWEUNetDecoder(
            self.encoder,
            num_classes,
            n_conv_per_stage_decoder,
            deep_supervision,
            tuple(experts),
            nonlin_first,
        )

    def forward(self, x: torch.Tensor):
        skips, caches = self.encoder(x)
        return self.decoder(skips, caches)

    def compute_conv_feature_map_size(self, input_size: Sequence[int]):
        if len(input_size) != convert_conv_op_to_dim(self.encoder.conv_op):
            raise ValueError("input_size must contain spatial dimensions only.")
        return self.encoder.compute_conv_feature_map_size(
            input_size
        ) + self.decoder.compute_conv_feature_map_size(input_size)

    @staticmethod
    def initialize(module):
        InitWeights_He(1e-2)(module)
        if isinstance(module, MoWEDown):
            module.reset_router_output()
