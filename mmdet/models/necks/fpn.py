# Copyright (c) OpenMMLab. All rights reserved.
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule
from mmcv.runner import BaseModule, auto_fp16

from ..builder import NECKS
from mmcv.cnn import ConvModule

import torch
import cv2
import numpy as np


from mmdet.models.functions.TFDM import TFD
from mmdet.models.functions.direction import *
from mmdet.models.functions.TFD.canny import CannyFilter
from mmdet.models.functions.ASFF import ASFFBasicBlock, ASFF_5
from mmdet.models.functions.self_attention import AugAttentionModule
from mmdet.models.functions.DENOISE.adnet import ADNet
from mmdet.models.functions.scconv import ScConv


loss_dict = {'loss': 0}


@NECKS.register_module()
class FPN(BaseModule):
    r"""Feature Pyramid Network.

    This is an implementation of paper `Feature Pyramid Networks for Object
    Detection <https://arxiv.org/abs/1612.03144>`_.

    Args:
        in_channels (List[int]): Number of input channels per scale.
        out_channels (int): Number of output channels (used at each scale)
        num_outs (int): Number of output scales.
        start_level (int): Index of the start input backbone level used to
            build the feature pyramid. Default: 0.
        end_level (int): Index of the end input backbone level (exclusive) to
            build the feature pyramid. Default: -1, which means the last level.
        add_extra_convs (bool | str): If bool, it decides whether to add conv
            layers on top of the original feature maps. Default to False.
            If True, it is equivalent to `add_extra_convs='on_input'`.
            If str, it specifies the source feature map of the extra convs.
            Only the following options are allowed

            - 'on_input': Last feat map of neck inputs (i.e. backbone feature).
            - 'on_lateral':  Last feature map after lateral convs.
            - 'on_output': The last output feature map after fpn convs.
        relu_before_extra_convs (bool): Whether to apply relu before the extra
            conv. Default: False.
        no_norm_on_lateral (bool): Whether to apply norm on lateral.
            Default: False.
        conv_cfg (dict): Config dict for convolution layer. Default: None.
        norm_cfg (dict): Config dict for normalization layer. Default: None.
        act_cfg (str): Config dict for activation layer in ConvModule.
            Default: None.
        upsample_cfg (dict): Config dict for interpolate layer.
            Default: `dict(mode='nearest')`
        init_cfg (dict or list[dict], optional): Initialization config dict.

    Example:
        >>> import torch
        >>> in_channels = [2, 3, 5, 7]
        >>> scales = [340, 170, 84, 43]
        >>> inputs = [torch.rand(1, c, s, s)
        ...           for c, s in zip(in_channels, scales)]
        >>> self = FPN(in_channels, 11, len(in_channels)).eval()
        >>> outputs = self.forward(inputs)
        >>> for i in range(len(outputs)):
        ...     print(f'outputs[{i}].shape = {outputs[i].shape}')
        outputs[0].shape = torch.Size([1, 11, 340, 340])
        outputs[1].shape = torch.Size([1, 11, 170, 170])
        outputs[2].shape = torch.Size([1, 11, 84, 84])
        outputs[3].shape = torch.Size([1, 11, 43, 43])
    """

    def __init__(self,
                 in_channels,
                 out_channels,
                 num_outs,
                 start_level=0,
                 end_level=-1,
                 add_extra_convs=False,
                 relu_before_extra_convs=False,
                 no_norm_on_lateral=False,
                 conv_cfg=None,
                 norm_cfg=None,
                 act_cfg=None,
                 upsample_cfg=dict(mode='nearest'),
                 init_cfg=dict(
                     type='Xavier', layer='Conv2d', distribution='uniform')):
        super(FPN, self).__init__(init_cfg)
        assert isinstance(in_channels, list)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_ins = len(in_channels)
        self.num_outs = num_outs
        self.relu_before_extra_convs = relu_before_extra_convs
        self.no_norm_on_lateral = no_norm_on_lateral
        self.fp16_enabled = False
        self.upsample_cfg = upsample_cfg.copy()

        if end_level == -1:
            self.backbone_end_level = self.num_ins
            assert num_outs >= self.num_ins - start_level
        else:
            # if end_level < inputs, no extra level is allowed
            self.backbone_end_level = end_level
            assert end_level <= len(in_channels)
            assert num_outs == end_level - start_level
        self.start_level = start_level
        self.end_level = end_level
        self.add_extra_convs = add_extra_convs
        assert isinstance(add_extra_convs, (str, bool))
        if isinstance(add_extra_convs, str):
            # Extra_convs_source choices: 'on_input', 'on_lateral', 'on_output'
            assert add_extra_convs in ('on_input', 'on_lateral', 'on_output')
        elif add_extra_convs:  # True
            self.add_extra_convs = 'on_input'



        self.lateral_convs = nn.ModuleList()
        self.fpn_convs = nn.ModuleList()

        self.double_channel = out_channels * 2


        #
        # ASFF
        self.asff1 = ASFF_5(inter_dim=256)
        self.asff2 = ASFF_5(inter_dim=256)
        self.asff3 = ASFF_5(inter_dim=256)
        self.asff4 = ASFF_5(inter_dim=256)
        self.asff5 = ASFF_5(inter_dim=256)

        self.blocks_scalezero = nn.Sequential(
            ASFFBasicBlock(256, 256),
        )

        #self_attention_QKV
        self.augatt = AugAttentionModule()



        #TFD
        self.myb1 = TFD(256, 256)

        self.dsup = nn.Conv2d(3, 256, 1)
        self.dsn1 = nn.Conv2d(256, 1, 1)
        self.sigmoid = nn.Sigmoid()
        self.fuse_tfd = nn.Conv2d(256, 1, kernel_size=1, padding=0, bias=False)


        #canny filter
        self.canny = CannyFilter()
        self.cw = nn.Conv2d(2, 1, kernel_size=1, padding=0, bias=False)

        ####大论文第三章内容***start
        self.denoise = ADNet(channels=256)
        self.resblock = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels, momentum=0.1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels, momentum=0.1),
            nn.ReLU(inplace=True),
        )

        #创新点2
        self.scconv = ScConv(256)
        #

        ####大论文第三章内容***end

        for i in range(self.start_level, self.backbone_end_level):
            l_conv = ConvModule(
                in_channels[i],
                out_channels,
                1,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg if not self.no_norm_on_lateral else None,
                act_cfg=act_cfg,
                inplace=False)
            fpn_conv = ConvModule(
                out_channels,
                out_channels,
                3,
                padding=1,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg,
                inplace=False)

            self.lateral_convs.append(l_conv)
            self.fpn_convs.append(fpn_conv)

        # add extra conv layers (e.g., RetinaNet)
        extra_levels = num_outs - self.backbone_end_level + self.start_level
        if self.add_extra_convs and extra_levels >= 1:
            for i in range(extra_levels):
                if i == 0 and self.add_extra_convs == 'on_input':
                    in_channels = self.in_channels[self.backbone_end_level - 1]
                else:
                    in_channels = out_channels
                extra_fpn_conv = ConvModule(
                    in_channels,
                    out_channels,
                    3,
                    stride=2,
                    padding=1,
                    conv_cfg=conv_cfg,
                    norm_cfg=norm_cfg,
                    act_cfg=act_cfg,
                    inplace=False)
                self.fpn_convs.append(extra_fpn_conv)

    @auto_fp16()
    def forward(self, inputs):
        """Forward function."""
        inputs_grad = inputs[1]
        inputs_md = inputs[2]
        inputs = inputs[0]

        assert len(inputs) == len(self.in_channels)

        # build laterals
        laterals = [
            lateral_conv(inputs[i + self.start_level])
            for i, lateral_conv in enumerate(self.lateral_convs)
        ]

        # build top-down path
        used_backbone_levels = len(laterals)
        for i in range(used_backbone_levels - 1, 0, -1):
            # In some cases, fixing `scale factor` (e.g. 2) is preferred, but
            #  it cannot co-exist with `size` in `F.interpolate`.
            if 'scale_factor' in self.upsample_cfg:
                # fix runtime error of "+=" inplace operation in PyTorch 1.10
                laterals[i - 1] = laterals[i - 1] + F.interpolate(
                    laterals[i], **self.upsample_cfg)
            else:
                prev_shape = laterals[i - 1].shape[2:]
                laterals[i - 1] = laterals[i - 1] + F.interpolate(
                    laterals[i], size=prev_shape, **self.upsample_cfg)

        # build outputs
        # part 1: from original levels
        outs = [
            self.fpn_convs[i](laterals[i]) for i in range(used_backbone_levels)
        ]
        # part 2: add extra levels
        if self.num_outs > len(outs):
            # use max pool to get more levels on top of outputs
            # (e.g., Faster R-CNN, Mask R-CNN)
            if not self.add_extra_convs:
                for i in range(self.num_outs - used_backbone_levels):
                    outs.append(F.max_pool2d(outs[-1], 1, stride=2))
            # add conv layers on top of original feature maps (RetinaNet)
            else:
                if self.add_extra_convs == 'on_input':
                    extra_source = inputs[self.backbone_end_level - 1]
                elif self.add_extra_convs == 'on_lateral':
                    extra_source = laterals[-1]
                elif self.add_extra_convs == 'on_output':
                    extra_source = outs[-1]
                else:
                    raise NotImplementedError
                outs.append(self.fpn_convs[used_backbone_levels](extra_source))
                for i in range(used_backbone_levels + 1, self.num_outs):
                    if self.relu_before_extra_convs:
                        outs.append(self.fpn_convs[i](F.relu(outs[-1])))
                    else:
                        outs.append(self.fpn_convs[i](outs[-1]))


        xfpn0 = outs[0]
        xfpn1 = outs[1]
        xfpn2 = outs[2]
        xfpn3 = outs[3]
        xfpn4 = outs[4]
        x_grad = inputs_grad

        _, _, hei1, wid1 = outs[0].shape
        _, _, hei2, wid2 = outs[1].shape
        _, _, hei3, wid3 = outs[2].shape
        _, _, hei4, wid4 = outs[3].shape
        _, _, hei5, wid5 = outs[4].shape
        md = inputs_md


        xfpn0, loss0 = self.denoise(xfpn0)
        loss = loss0


        sc_xfpn1 = self.scconv(xfpn0)
        sc_xfpn2 = F.interpolate(sc_xfpn1, size=[hei2, wid2], mode='bicubic', align_corners=True)
        sc_xfpn3 = F.interpolate(sc_xfpn1, size=[hei3, wid3], mode='bicubic', align_corners=True)
        sc_xfpn4 = F.interpolate(sc_xfpn1, size=[hei4, wid4], mode='bicubic', align_corners=True)
        sc_xfpn5 = F.interpolate(sc_xfpn1, size=[hei5, wid5], mode='bicubic', align_corners=True)

        xfpn1 = xfpn1 + sc_xfpn2
        xfpn2 = xfpn2 + sc_xfpn3
        xfpn3 = xfpn3 + sc_xfpn4
        xfpn4 = xfpn4 + sc_xfpn5


        canny = self.canny(md)
        canny1 = F.interpolate(canny, size=[hei1, wid1], mode='bicubic', align_corners=True)

        m1f = F.interpolate(x_grad, size=[hei1 * 4, wid1 * 4], mode='bicubic', align_corners=True)
        m1f = self.dsup(m1f)
        s1 = F.interpolate(self.dsn1(xfpn0), size=[hei1 * 4, wid1 * 4], mode='bicubic', align_corners=True)
        cs1 = self.myb1(m1f, s1)
        cs1 = self.fuse_tfd(cs1)
        cs1 = F.interpolate(cs1, size=[hei1, wid1], mode='bicubic', align_corners=True)
        edge_out1 = self.sigmoid(cs1)
        cat1 = torch.cat((edge_out1, canny1), dim=1)
        acts1 = self.cw(cat1)
        edge_out1 = self.sigmoid(acts1)


        exfpn0 = F.interpolate(xfpn0, size=[hei5, wid5], mode='bicubic')
        exfpn1 = F.interpolate(xfpn1, size=[hei5, wid5], mode='bicubic')
        exfpn2 = F.interpolate(xfpn2, size=[hei5, wid5], mode='bicubic')
        exfpn3 = F.interpolate(xfpn3, size=[hei5, wid5], mode='bicubic')


        fuse5 = self.asff5(exfpn0, exfpn1, exfpn2, exfpn3, xfpn4)
        fuse5 = self.blocks_scalezero(fuse5)

        outputs0 = xfpn0 + edge_out1 * xfpn0
        outputs1 = xfpn1
        outputs2 = xfpn2
        outputs3 = xfpn3
        outputs4 = fuse5

        outputs = (outputs0, outputs1, outputs2, outputs3, outputs4)


        loss_dict['loss'] = loss
        return tuple(outputs)
