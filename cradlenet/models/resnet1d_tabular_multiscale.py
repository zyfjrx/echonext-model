from typing import Optional, Sequence, Tuple, Type

import torch
import torch.nn as nn


class MultiScaleBasicBlock1d(nn.Module):
    expansion = 1

    @staticmethod
    def _branch_channels(total_planes: int, num_branches: int) -> Tuple[int, ...]:
        base = total_planes // num_branches
        remainder = total_planes % num_branches
        return tuple(base + (1 if i < remainder else 0) for i in range(num_branches))

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        dropout: float = 0.5,
        kernel_sizes: Sequence[int] = (3, 7, 15),
        bias: bool = False,
        inplace: bool = True,
    ):
        super().__init__()
        branch_planes = self._branch_channels(planes, len(kernel_sizes))
        self.branches1 = nn.ModuleList(
            [
                nn.Conv1d(
                    inplanes,
                    branch_plane,
                    kernel_size=kernel_size,
                    stride=stride,
                    padding=kernel_size // 2,
                    bias=bias,
                )
                for kernel_size, branch_plane in zip(kernel_sizes, branch_planes)
            ]
        )
        self.bn1 = nn.BatchNorm1d(planes)
        self.relu = nn.ReLU(inplace=inplace)
        self.dropout = nn.Dropout(p=dropout)

        self.branches2 = nn.ModuleList(
            [
                nn.Conv1d(
                    planes,
                    branch_plane,
                    kernel_size=kernel_size,
                    stride=1,
                    padding=kernel_size // 2,
                    bias=bias,
                )
                for kernel_size, branch_plane in zip(kernel_sizes, branch_planes)
            ]
        )
        self.bn2 = nn.BatchNorm1d(planes)
        self.downsample = downsample

    def _multiscale_conv(
        self, x: torch.Tensor, branches: nn.ModuleList
    ) -> torch.Tensor:
        return torch.cat([branch(x) for branch in branches], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self._multiscale_conv(x, self.branches1)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self._multiscale_conv(out, self.branches2)
        out = self.bn2(out)
        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        out = self.relu(out)
        return out


class ResNet1dWithTabular(nn.Module):
    """Baseline EchoNext model with multi-scale convolutions inside each block."""

    def __init__(
        self,
        len_tabular_feature_vector: int,
        filter_size: int = 64,
        input_channels: int = 12,
        dropout_value: float = 0.5,
        num_classes: int = 1,
        conv1_kernel_size: int = 15,
        conv1_stride: int = 2,
        padding: int = 7,
        bias: bool = False,
    ):
        super().__init__()
        self.inplanes = filter_size
        self.layers = [3, 4, 6, 3]
        self.conv1 = nn.Conv1d(
            input_channels,
            self.inplanes,
            kernel_size=conv1_kernel_size,
            stride=conv1_stride,
            padding=padding,
            bias=bias,
        )
        self.dropout_value = dropout_value
        self.bn1 = nn.BatchNorm1d(self.inplanes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(MultiScaleBasicBlock1d, filter_size, self.layers[0])
        self.layer2 = self._make_layer(
            MultiScaleBasicBlock1d, 2 * filter_size, self.layers[1], stride=2
        )
        self.layer3 = self._make_layer(
            MultiScaleBasicBlock1d, 4 * filter_size, self.layers[2], stride=2
        )
        self.layer4 = self._make_layer(
            MultiScaleBasicBlock1d, 8 * filter_size, self.layers[3], stride=2
        )
        self.adaptiveavgpool = nn.AdaptiveAvgPool1d(1)
        self.adaptivemaxpool = nn.AdaptiveMaxPool1d(1)
        self.output = nn.Linear(
            8 * filter_size * MultiScaleBasicBlock1d.expansion * 2 + len_tabular_feature_vector,
            num_classes,
        )
        self.dropout = nn.Dropout(dropout_value)

    def _make_layer(
        self, block: Type[nn.Module], planes: int, blocks: int, stride: int = 1
    ) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv1d(
                    self.inplanes,
                    planes * block.expansion,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm1d(planes * block.expansion),
            )
        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample, dropout=self.dropout_value))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, dropout=self.dropout_value))
        return nn.Sequential(*layers)

    def forward(self, x_and_tabular: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        x, tabular = x_and_tabular
        x = torch.transpose(x, 2, 3)
        x = torch.squeeze(x, 1)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x1 = self.adaptiveavgpool(x)
        x2 = self.adaptivemaxpool(x)
        x = torch.cat((x1, x2), dim=1)
        x = self.dropout(x)
        x = x.view(x.size(0), -1)
        x = torch.cat((x, tabular), dim=1)
        out = self.output(x)
        return torch.squeeze(out, 1)
if __name__ == '__main__':
    model = ResNet1dWithTabular(len_tabular_feature_vector=7,filter_size=128)
    print(model)
