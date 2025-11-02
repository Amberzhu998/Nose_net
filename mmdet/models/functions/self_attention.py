import torch
from torch import nn
import torch.nn.functional as F

class AugAttentionModule(nn.Module):
    def __init__(self, input_channels=8):
        super(AugAttentionModule, self).__init__()
        self.query_transform = nn.Sequential(
            nn.Conv2d(input_channels, input_channels, kernel_size=1, stride=1, padding=0),
            nn.Conv2d(input_channels, input_channels, kernel_size=1, stride=1, padding=0),
        )
        self.key_transform = nn.Sequential(
            nn.Conv2d(input_channels, input_channels, kernel_size=1, stride=1, padding=0),
            nn.Conv2d(input_channels, input_channels, kernel_size=1, stride=1, padding=0),
        )
        self.value_transform = nn.Sequential(
            nn.Conv2d(input_channels, input_channels, kernel_size=1, stride=1, padding=0),
            nn.Conv2d(input_channels, input_channels, kernel_size=1, stride=1, padding=0),
        )
        self.scale = 1.0 / (input_channels ** 0.5)
        self.conv = nn.Sequential(
            nn.Conv2d(input_channels, input_channels, kernel_size=1, stride=1, padding=0),
            nn.ReLU(inplace=True),
        )
        # self.conv = nn.Sequential(
        #     nn.Conv2d(input_channels, input_channels, kernel_size=3, stride=1, padding=0),
        #     nn.ReLU(inplace=True),
        # )

        ###########################################
        # self.conv1 = nn.Sequential(
        #     nn.Conv2d(input_channels, input_channels, kernel_size=1),
        #     nn.BatchNorm2d(input_channels),
        #     nn.ReLU(inplace=True),
        # )
        # self.conv2 = nn.Sequential(
        #     nn.Conv2d(input_channels, input_channels, kernel_size=3, dilation=2, padding=2),
        #     nn.BatchNorm2d(input_channels),
        #     nn.ReLU(inplace=True),
        # )
        # self.conv3 = nn.Sequential(
        #     nn.Conv2d(input_channels, input_channels, kernel_size=3, dilation=4, padding=4),
        #     nn.BatchNorm2d(input_channels),
        #     nn.ReLU(inplace=True),
        # )
        # self.conv4 = nn.Sequential(
        #     nn.Conv2d(input_channels, input_channels, kernel_size=3, dilation=6, padding=6),
        #     nn.BatchNorm2d(input_channels),
        #     nn.ReLU(inplace=True),
        # )
        #
        # self.linear = nn.Sequential(
        #     nn.Conv2d(input_channels, input_channels // 4, kernel_size=1, stride=1, padding=0),
        #     nn.BatchNorm2d(input_channels // 4),
        #     nn.ReLU(True),
        #
        #     nn.Conv2d(input_channels // 4, input_channels, 1, 1, 0),
        #     nn.BatchNorm2d(input_channels),
        # )
        # self.dechannnel = nn.Sequential(
        #     nn.Conv2d(input_channels * 4, input_channels, kernel_size=1, stride=1, padding=0),
        #     nn.ReLU(inplace=True),
        # )

    def forward(self, x):
        B, C, H, W = x.size()
        #x = self.conv(x)
        # #######
        # _, _, hei, wid = x.shape
        # x1 = self.conv1(x)
        # x2 = self.conv2(x)
        # x3 = self.conv3(x)
        # x4 = self.conv4(x)
        # x_concat = torch.cat((x1, x2, x3, x4), dim=1)
        # x_dechannel = self.dechannnel(x_concat)
        # x = x_dechannel + x
        # x = self.linear(x)
        # #######
        x_query = self.query_transform(x).view(B, C, -1).permute(0, 2, 1)  # B,HW,C
        # x_key: C,BHW
        x_key = self.key_transform(x).view(B, C, -1)  # B, C,HW
        # x_value: BHW, C
        x_value = self.value_transform(x).view(B, C, -1).permute(0, 2, 1)  # B,HW,C
        attention_bmm = torch.bmm(x_query, x_key)*self.scale # B, HW, HW
        attention = F.softmax(attention_bmm, dim=-1)
        attention_sort = torch.sort(attention_bmm, dim=-1, descending=True)[1]
        attention_sort = torch.sort(attention_sort, dim=-1)[1]
        #####
        attention_positive_num = torch.ones_like(attention).cuda()
        attention_positive_num[attention_bmm < 0] = 0
        att_pos_mask = attention_positive_num.clone()
        attention_positive_num = torch.sum(attention_positive_num, dim=-1, keepdim=True).expand_as(attention_sort)
        attention_sort_pos = attention_sort.float().clone()
        apn = attention_positive_num-1
        attention_sort_pos[attention_sort > apn] = 0
        attention_mask = ((attention_sort_pos+1)**3)*att_pos_mask + (1-att_pos_mask)
        out = torch.bmm(attention*attention_mask, x_value)
        out = out.view(B, H, W, C).permute(0, 3, 1, 2)
        return out