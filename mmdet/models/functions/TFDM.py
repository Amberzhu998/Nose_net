import torch.nn as nn
from mmdet.models.backbones.resnet import BasicBlock1
from mmdet.models.functions.TFD import GatedSpatialConv as gsc



class TFD(nn.Module):
    def __init__(self, inch, outch):
        super(TFD, self).__init__()
        self.res1 = BasicBlock1(inch, outch, stride=1, downsample=None)
        self.res2 = BasicBlock1(inch, outch, stride=1, downsample=None)
        self.gate = gsc.GatedSpatialConv2d(inch, outch)

    def forward(self,x,f_x):
        u_0 = x
        u_1, delta_u_0 = self.res1(u_0)
        _, u_2 = self.res2(u_1)
        u_3_pre = self.gate(u_2, f_x)
        u_3 = 3 * delta_u_0 + u_2 + u_3_pre
        return u_3