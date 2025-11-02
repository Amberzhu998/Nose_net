import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict
from mmdet.models.functions.multi_scale_module import FoldConv_aspp, PAFEM, ASPP
from mmdet.models.functions.self_attention import AugAttentionModule
from ..functions.transxnet import DynamicConv2d

def BasicConv(filter_in, filter_out, kernel_size, stride=1, pad=None):
    if not pad:
        pad = (kernel_size - 1) // 2 if kernel_size else 0
    else:
        pad = pad
    return nn.Sequential(OrderedDict([
        ("conv", nn.Conv2d(filter_in, filter_out, kernel_size=kernel_size, stride=stride, padding=pad, bias=False)),
        ("bn", nn.BatchNorm2d(filter_out)),
        ("relu", nn.ReLU(inplace=True)),
    ]))

class ASFFBasicBlock(nn.Module):
    expansion = 1

    def __init__(self, filter_in, filter_out):
        super(ASFFBasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(filter_in, filter_out, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(filter_out, momentum=0.1)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(filter_out, filter_out, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(filter_out, momentum=0.1)

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += residual
        out = self.relu(out)

        return out

class ASFF_2(nn.Module):
    def __init__(self, inter_dim=256):
        super(ASFF_2, self).__init__()

        self.inter_dim = inter_dim
        compress_c = 8

        self.weight_level_1 = BasicConv(self.inter_dim, compress_c, 1, 1)
        self.weight_level_2 = BasicConv(self.inter_dim, compress_c, 1, 1)

        self.weight_levels = nn.Conv2d(compress_c * 2, 2, kernel_size=1, stride=1, padding=0)

        self.conv = BasicConv(self.inter_dim, self.inter_dim, 3, 1)

    def forward(self, input1, input2):
        level_1_weight_v = self.weight_level_1(input1)
        level_2_weight_v = self.weight_level_2(input2)

        levels_weight_v = torch.cat((level_1_weight_v, level_2_weight_v), 1)
        levels_weight = self.weight_levels(levels_weight_v)
        levels_weight = F.softmax(levels_weight, dim=1)

        fused_out_reduced = input1 * levels_weight[:, 0:1, :, :] + \
                            input2 * levels_weight[:, 1:2, :, :]

        out = self.conv(fused_out_reduced)

        return out


class ASFF_3(nn.Module):
    def __init__(self, inter_dim=256):
        super(ASFF_3, self).__init__()

        self.inter_dim = inter_dim
        compress_c = 8

        self.weight_level_1 = BasicConv(self.inter_dim, compress_c, 1, 1)
        self.weight_level_2 = BasicConv(self.inter_dim, compress_c, 1, 1)
        self.weight_level_3 = BasicConv(self.inter_dim, compress_c, 1, 1)

        self.weight_levels = nn.Conv2d(compress_c * 3, 3, kernel_size=1, stride=1, padding=0)

        self.conv = BasicConv(self.inter_dim, self.inter_dim, 3, 1)

    def forward(self, input1, input2, input3):
        level_1_weight_v = self.weight_level_1(input1)
        level_2_weight_v = self.weight_level_2(input2)
        level_3_weight_v = self.weight_level_3(input3)

        levels_weight_v = torch.cat((level_1_weight_v, level_2_weight_v, level_3_weight_v), 1)
        levels_weight = self.weight_levels(levels_weight_v)
        levels_weight = F.softmax(levels_weight, dim=1)

        fused_out_reduced = input1 * levels_weight[:, 0:1, :, :] + \
                            input2 * levels_weight[:, 1:2, :, :] + \
                            input3 * levels_weight[:, 2:, :, :]

        out = self.conv(fused_out_reduced)

        return out


class ASFF_4(nn.Module):
    def __init__(self, inter_dim=256):
        super(ASFF_4, self).__init__()

        self.inter_dim = inter_dim
        compress_c = 8

        self.weight_level_0 = BasicConv(self.inter_dim, compress_c, 1, 1)
        self.weight_level_1 = BasicConv(self.inter_dim, compress_c, 1, 1)
        self.weight_level_2 = BasicConv(self.inter_dim, compress_c, 1, 1)
        self.weight_level_3 = BasicConv(self.inter_dim, compress_c, 1, 1)

        self.weight_levels = nn.Conv2d(compress_c * 4, 4, kernel_size=1, stride=1, padding=0)

        self.conv = BasicConv(self.inter_dim, self.inter_dim, 3, 1)

    def forward(self, input0, input1, input2, input3):
        level_0_weight_v = self.weight_level_0(input0)
        level_1_weight_v = self.weight_level_1(input1)
        level_2_weight_v = self.weight_level_2(input2)
        level_3_weight_v = self.weight_level_3(input3)

        levels_weight_v = torch.cat((level_0_weight_v, level_1_weight_v, level_2_weight_v, level_3_weight_v), 1)
        levels_weight = self.weight_levels(levels_weight_v)
        levels_weight = F.softmax(levels_weight, dim=1)

        fused_out_reduced = input0 * levels_weight[:, 0:1, :, :] + \
                            input1 * levels_weight[:, 1:2, :, :] + \
                            input2 * levels_weight[:, 2:3, :, :] + \
                            input3 * levels_weight[:, 3:, :, :]

        out = self.conv(fused_out_reduced)

        return out


class ASFF_5(nn.Module):
    def __init__(self, inter_dim=256):
        super(ASFF_5, self).__init__()

        self.inter_dim = inter_dim
        compress_c = 8

        self.weight_level_0 = BasicConv(self.inter_dim, compress_c, 1, 1)
        self.weight_level_01 = BasicConv(self.inter_dim // 2, compress_c, 1, 1)
        self.down1 = BasicConv(16, 8, 1, 1)
        self.down128 = nn.Conv2d(256, 128, 1)


        self.weight_level_1 = BasicConv(self.inter_dim, compress_c, 1, 1)
        self.weight_level_11 = BasicConv(self.inter_dim // 2, compress_c, 1, 1)

        self.weight_level_2 = BasicConv(self.inter_dim, compress_c, 1, 1)
        self.weight_level_21 = BasicConv(self.inter_dim // 2, compress_c, 1, 1)

        self.weight_level_3 = BasicConv(self.inter_dim, compress_c, 1, 1)
        self.weight_level_31 = BasicConv(self.inter_dim // 2, compress_c, 1, 1)


        self.weight_level_4 = BasicConv(self.inter_dim, compress_c, 1, 1)
        self.weight_level_41 = BasicConv(self.inter_dim // 2, compress_c, 1, 1)


        self.augatt = AugAttentionModule()

        self.norm = nn.BatchNorm2d(compress_c)

        self.ffn = nn.Sequential(
            nn.Conv2d(compress_c, compress_c // 4, 1, 1, 0),
            nn.BatchNorm2d(compress_c // 4),
            nn.ReLU(True),

            nn.Conv2d(compress_c // 4, compress_c, 1, 1, 0),
            nn.BatchNorm2d(compress_c),
        )

        self.weight_levels = nn.Conv2d(compress_c * 5, 5, kernel_size=1, stride=1, padding=0)

        self.conv = BasicConv(self.inter_dim, self.inter_dim, 3, 1)


        self.local_unit = DynamicConv2d(

            dim = 8, kernel_size = 3, num_groups = 2)


        self.conv1 = nn.Sequential(
            nn.Conv2d(compress_c, compress_c, kernel_size=1),
            nn.BatchNorm2d(compress_c),
            nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(compress_c, compress_c, kernel_size=3, dilation=2, padding=2),
            nn.BatchNorm2d(compress_c),
            nn.ReLU(inplace=True),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(compress_c, compress_c, kernel_size=3, dilation=4, padding=4),
            nn.BatchNorm2d(compress_c),
            nn.ReLU(inplace=True),
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(compress_c, compress_c, kernel_size=3, dilation=6, padding=6),
            nn.BatchNorm2d(compress_c),
            nn.ReLU(inplace=True),
        )

        self.linear = nn.Sequential(
            nn.Conv2d(compress_c, compress_c // 4, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(compress_c // 4),
            nn.ReLU(True),

            nn.Conv2d(compress_c // 4, compress_c, 1, 1, 0),
            nn.BatchNorm2d(compress_c),
        )
        self.dechannnel = nn.Sequential(
            nn.Conv2d(compress_c * 4, compress_c, kernel_size=1, stride=1, padding=0),
            nn.ReLU(inplace=True),
        )





#################改1
    def forward(self, input0, input1, input2, input3, input4):
###input0
        alpha = 1
        beta = 1

        w1 = self.weight_level_0(input0)
        weight1 = w1
        _, _, hei, wid = weight1.shape
        weight1 = self.conv1(weight1)
        x11 = self.conv1(weight1)
        x21 = self.conv2(weight1)
        x31 = self.conv3(weight1)
        x41 = self.conv4(weight1)
        x_concat1 = torch.cat((x11, x21, x31, x41), dim=1)
        x_dechannel1 = self.dechannnel(x_concat1)
        weight1 = x_dechannel1 + weight1
        weight1 = self.linear(weight1)
        yb1 = weight1

        weight11 = weight1
        weight21 = weight1
        yid1 = beta * self.local_unit(weight11)
        ya1 = alpha * self.augatt(weight21)
        yjaem1 = yb1 + yid1 + ya1 + w1
        #yjaem1 = self.norm(yjaem1)
        yjaem1 = self.ffn(yjaem1)

##input1
        w2 = self.weight_level_1(input1) #1x1 conv
        weight2 = w2
        _, _, hei, wid = weight2.shape
        weight2 = self.conv1(weight2)
        x12 = self.conv1(weight2)
        x22 = self.conv2(weight2)
        x32 = self.conv3(weight2)
        x42 = self.conv4(weight2)
        x_concat2 = torch.cat((x12, x22, x32, x42), dim=1)
        x_dechannel2 = self.dechannnel(x_concat2)
        weight2 = x_dechannel2 + weight2
        weight2 = self.linear(weight2)
        yb2 = weight2

        weight12 = weight2
        weight22 = weight2
        yid2 = beta * self.local_unit(weight12)
        ya2 = alpha * self.augatt(weight22)
        yjaem2 = yb2 + yid2 + ya2 + w2

        yjaem2 = self.ffn(yjaem2)

##input2
        w3 = self.weight_level_2(input2)
        weight3 = w3
        _, _, hei, wid = weight3.shape
        weight3 = self.conv1(weight3)
        x13 = self.conv1(weight3)
        x23 = self.conv2(weight3)
        x33 = self.conv3(weight3)
        x43 = self.conv4(weight3)
        x_concat3 = torch.cat((x13, x23, x33, x43), dim=1)
        x_dechannel3 = self.dechannnel(x_concat3)
        weight3 = x_dechannel3 + weight3
        weight3 = self.linear(weight3)
        yb3 = weight3

        weight13 = weight3
        weight23 = weight3
        yid3 = beta * self.local_unit(weight13)
        ya3 = alpha * self.augatt(weight23)
        yjaem3 = yb3 + yid3 + ya3 + w3
        #yjaem3 = self.norm(yjaem3)
        yjaem3 = self.ffn(yjaem3)

##input3
        w4 = self.weight_level_3(input3) #1x1 conv
        weight4 = w4
        _, _, hei, wid = weight4.shape
        weight4 = self.conv1(weight4)
        x14 = self.conv1(weight4)
        x24 = self.conv2(weight4)
        x34 = self.conv3(weight4)
        x44 = self.conv4(weight4)
        x_concat4 = torch.cat((x14, x24, x34, x44), dim=1)
        x_dechannel4 = self.dechannnel(x_concat4)
        weight4 = x_dechannel4 + weight4
        weight4 = self.linear(weight4)
        yb4 = weight4

        weight14 = weight4
        weight24 = weight4
        yid4 = beta * self.local_unit(weight14)
        ya4 = alpha * self.augatt(weight24)
        yjaem4 = yb4 + yid4 + ya4 + w4
        #yjaem4 = self.norm(yjaem4)
        yjaem4 = self.ffn(yjaem4)

##input4
        w5 = self.weight_level_4(input4) #1x1 conv
        weight5 = w5
        _, _, hei, wid = weight5.shape
        weight5 = self.conv1(weight5)
        x15 = self.conv1(weight5)
        x25 = self.conv2(weight5)
        x35 = self.conv3(weight5)
        x45 = self.conv4(weight5)
        x_concat5 = torch.cat((x15, x25, x35, x45), dim=1)
        x_dechannel5 = self.dechannnel(x_concat5)
        weight5 = x_dechannel5 + weight5
        weight5 = self.linear(weight5)
        yb5 = weight5                         #空洞卷积

        weight15 = weight5
        weight25 = weight5
        yid5 = beta * self.local_unit(weight15)
        ya5 = alpha * self.augatt(weight25)
        yjaem5 = yb5 + yid5 + ya5 + w5
        #yjaem5 = self.norm(yjaem5)
        yjaem5 = self.ffn(yjaem5)



        levels_weight_v = torch.cat((yjaem1, yjaem2, yjaem3, yjaem4, yjaem5), 1)
        levels_weight = self.weight_levels(levels_weight_v)
        levels_weight = F.softmax(levels_weight, dim=1)

        fused_out_reduced = input0 * levels_weight[:, 0:1, :, :] + \
                            input1 * levels_weight[:, 1:2, :, :] + \
                            input2 * levels_weight[:, 2:3, :, :] + \
                            input3 * levels_weight[:, 3:4, :, :] + \
                            input4 * levels_weight[:, 4:, :, :]

        out = self.conv(fused_out_reduced)

        return out





