import torch
import torch.nn as nn
from mmdet.models.functions.multi_scale_module import FoldConv_aspp, PAFEM, ASPP,  BasicRFB

class AsymBiChaFuseReduce(nn.Module):
    def __init__(self, in_high_channels, in_mid_channels, in_low_channels, out_channels=256, r=4):
        super(AsymBiChaFuseReduce, self).__init__()

        assert in_low_channels == out_channels
        self.high_channels = in_high_channels
        self.in_mid_channels = in_mid_channels
        self.low_channels = in_low_channels
        self.out_channels = out_channels
        self.bottleneck_channels = int(out_channels // r)
        self.cw = nn.Conv2d(512, 1, kernel_size=1, padding=0, bias=False)
        self.sigmoid = nn.Sigmoid()

        self.feature_high = nn.Sequential(
            nn.Conv2d(self.in_mid_channels, self.out_channels, 1, 1, 0),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(True),
        )

        self.topdown = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(self.low_channels, self.bottleneck_channels, 1, 1, 0),
            nn.BatchNorm2d(self.bottleneck_channels),
            nn.ReLU(True),


            nn.Conv2d(self.bottleneck_channels, self.out_channels, 1, 1, 0),
            nn.BatchNorm2d(self.out_channels),
            nn.ReLU(True),


        )
#添加中间一路
        self.midway = nn.Sequential(

            nn.Conv2d(self.out_channels, self.bottleneck_channels, 1, 1, 0),
            nn.BatchNorm2d(self.bottleneck_channels),
            nn.ReLU(True),
            FoldConv_aspp(in_channel=self.bottleneck_channels,
                                        out_channel=self.bottleneck_channels,
                                        out_size=64,
                                        kernel_size=3,
                                        stride=1,
                                        padding=2,
                                        dilation=2,
                                        win_size=2,
                                        win_padding=0,
                                        ),
            nn.BatchNorm2d(self.bottleneck_channels),
            nn.PReLU(),
            #BasicRFB(self.bottleneck_channels, self.bottleneck_channels),
            # nn.BatchNorm2d(self.bottleneck_channels),
            # nn.ReLU(True),

            nn.Conv2d(self.bottleneck_channels, self.out_channels, 1, 1, 0),
            nn.BatchNorm2d(self.out_channels),
            nn.ReLU(True),

        )

        self.bottomup = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),#添加池化

            nn.Conv2d(self.high_channels, self.bottleneck_channels, 1, 1, 0),
            nn.BatchNorm2d(self.bottleneck_channels),
            nn.ReLU(True),


            nn.Conv2d(self.bottleneck_channels, self.out_channels, 1, 1, 0),
            nn.BatchNorm2d(self.out_channels),
            nn.ReLU(True),

        )

        self.post = nn.Sequential(
            nn.Conv2d(self.out_channels, self.out_channels, 3, 1, 1),
            nn.BatchNorm2d(self.out_channels),
            nn.ReLU(True),
        )

    # def forward(self, xh, xl):
    #     xh = self.feature_high(xh)
    #
    #     topdown_wei = self.topdown(xh)
    #     bottomup_wei = self.bottomup(xl)
    #     xs = 2 * xl * topdown_wei + 2 * xh * bottomup_wei
    #     #xs = 2 * xl * topdown_wei
    #
    #     out = self.post(xs)
    #     return out

    def forward(self, xl, xm, xh):
        xm = self.feature_high(xm)

        topdown_wei = self.topdown(xl)
        midway_wei = self.midway(xm)
        bottomup_wei = self.bottomup(xh)
        cat = torch.cat((topdown_wei, bottomup_wei), dim=1)
        acts = self.cw(cat)
        x_wei = self.sigmoid(acts)

        xs = xl * midway_wei + xh * midway_wei + xm * x_wei
        #xs = 2 * xl * topdown_wei

        out = self.post(xs)
        return out
class AAsymBiChaFuseReduce(nn.Module):
    def __init__(self, in_high_channels, in_low_channels, out_channels=256, r=4):
        super(AAsymBiChaFuseReduce, self).__init__()

        assert in_low_channels == out_channels
        self.high_channels = in_high_channels
        self.low_channels = in_low_channels
        self.out_channels = out_channels
        self.bottleneck_channels = int(out_channels // r)

        self.feature_high = nn.Sequential(
            nn.Conv2d(self.high_channels, self.out_channels, 1, 1, 0),
            nn.GroupNorm(4, out_channels),
            nn.ReLU(True),
        )

        self.topdown = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(self.out_channels, self.bottleneck_channels, 1, 1, 0),
            nn.GroupNorm(4, self.bottleneck_channels),
            nn.ReLU(True),

            nn.Conv2d(self.bottleneck_channels, self.out_channels, 1, 1, 0),
            nn.GroupNorm(4, self.out_channels),
            nn.Sigmoid(),
        )

        self.bottomup = nn.Sequential(
            nn.Conv2d(self.low_channels, self.bottleneck_channels, 1, 1, 0),
            nn.GroupNorm(4, self.bottleneck_channels),
            nn.ReLU(True),

            nn.Conv2d(self.bottleneck_channels, self.out_channels, 1, 1, 0),
            nn.GroupNorm(4, self.out_channels),
            nn.Sigmoid(),
        )

        self.post = nn.Sequential(
            nn.Conv2d(self.out_channels, self.out_channels, 3, 1, 1),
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