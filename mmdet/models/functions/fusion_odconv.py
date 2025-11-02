import torch
import torch.nn as nn

from mmdet.models.functions.odconv import ODConv2d

#构建ODCONV

def odconv3x3(in_planes, out_planes, stride=1, reduction=0.0625, kernel_num=1):
    return ODConv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1,
                    reduction=reduction, kernel_num=kernel_num)


def odconv1x1(in_planes, out_planes, stride=1, reduction=0.0625, kernel_num=1):
    return ODConv2d(in_planes, out_planes, kernel_size=1, stride=stride, padding=0,
                    reduction=reduction, kernel_num=kernel_num)




class AsymBiChaFuseReduce(nn.Module):
    def __init__(self, in_high_channels, in_low_channels, out_channels=256, r=4):
        super(AsymBiChaFuseReduce, self).__init__()

        assert in_low_channels == out_channels
        self.high_channels = in_high_channels
        self.low_channels = in_low_channels
        self.out_channels = out_channels
        self.bottleneck_channels = int(out_channels // r)

        self.feature_high = nn.Sequential(
            odconv1x1(self.high_channels, self.out_channels, stride=1, reduction=0.0625, kernel_num=1),
            nn.GroupNorm(4, out_channels),
            nn.ReLU(True),
        )

        self.topdown = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            odconv1x1(self.out_channels, self.bottleneck_channels, stride=1, reduction=0.0625, kernel_num=1),
            nn.GroupNorm(4, self.bottleneck_channels),
            nn.ReLU(True),

            odconv1x1(self.bottleneck_channels, self.out_channels, stride=1, reduction=0.0625, kernel_num=1),
            nn.GroupNorm(4, self.out_channels),
            nn.Sigmoid(),
        )

        self.bottomup = nn.Sequential(
            odconv1x1(self.low_channels, self.bottleneck_channels, stride=1, reduction=0.0625, kernel_num=1),
            nn.GroupNorm(4, self.bottleneck_channels),
            nn.ReLU(True),

            odconv1x1(self.bottleneck_channels, self.out_channels, stride=1, reduction=0.0625, kernel_num=1),
            nn.GroupNorm(4, self.out_channels),
            nn.Sigmoid(),
        )

        self.post = nn.Sequential(
            odconv3x3(self.out_channels, self.out_channels, stride=1, reduction=0.0625, kernel_num=1),
            nn.GroupNorm(4, self.out_channels),
            nn.ReLU(True),
        )

    def forward(self, xh, xl):
        xh = self.feature_high(xh)

        topdown_wei = self.topdown(xh)
        bottomup_wei = self.bottomup(xl)
        xs = 2 * xl * topdown_wei + 2 * xh * bottomup_wei
        #xs = 2 * xl * topdown_wei

        out = self.post(xs)
        return out
