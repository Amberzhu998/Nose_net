import torch
import torch.nn as nn
import random
from skimage.util import random_noise
import numpy as np
from torch import Tensor
class Conv_BN_Relu_first(nn.Module):
    def __init__(self,in_channels,out_channels,kernel_size,padding,groups,bias):
        super(Conv_BN_Relu_first,self).__init__()
        kernel_size = 3
        padding = 1
        features = 64
        groups =1
        self.conv = nn.Conv2d(in_channels=256, out_channels=features, kernel_size=kernel_size, padding=padding,groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(features)
        self.relu = nn.ReLU(inplace=True)
    def forward(self,x):
        return self.relu(self.bn(self.conv(x)))

class Conv_BN_Relu_other(nn.Module):
    def __init__(self,in_channels,out_channels,kernel_size,padding,groups,bias):
        super(Conv_BN_Relu_other,self).__init__()
        kernel_size = 3
        padding = 1
        features = out_channels
        groups =1
        self.conv = nn.Conv2d(in_channels=in_channels, out_channels=features, kernel_size=kernel_size, padding=padding,groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(features)
        self.relu = nn.ReLU(inplace=True)
    def forward(self,x):
        return self.relu(self.bn(self.conv(x)))


class Conv(nn.Module):
    def __init__(self,in_channels,out_channels,kernel_size,padding,groups,bais):
        super(Conv,self).__init__()
        kernel_size = 3
        padding = 1
        features = 1
        groups =1
        self.conv = nn.Conv2d(in_channels=256, out_channels=features, kernel_size=kernel_size, padding=padding,groups=groups, bias=False)
    def forward(self,x):
        return self.conv(x)

class Self_Attn(nn.Module):
    def __init__(self,in_dim):
        super(Self_Attn,self).__init__()
        self.chanel_in = in_dim
        self.query_conv = nn.Conv2d(in_channels=in_dim,out_channels=in_dim//8,kernel_size=1)
        self.key_conv = nn.Conv2d(in_channels=in_dim,out_channels=in_dim//8,kernel_size=1)
        self.value_conv = nn.Conv2d(in_channels=in_dim,out_channels=in_dim,kernel_size=1)
        self.gamma=nn.Parameter(torch.zeros(1))
        self.softmax=nn.Softmax(dim=-1)
    def forward(self,x):
        m_batchsize, C, width,height = x.size()
        proj_query = self.query_conv(x).view(m_batchsize,-1,width*height).permute(0,2,1)
        proj_key = self.key_conv(x).view(m_batchsize,-1,width*height)
        print(proj_query.size())
        print(proj_key.size())
        print('5')
        energy = torch.bmm(proj_query,proj_key)
        print ('6')
        #print energy.size()
        attention = self.softmax(energy)
        proj_value = self.value_conv(x).view(m_batchsize,-1,width*height)
        print('1')
        out = torch.bmm(proj_value,attention.permute(0,2,1))
        print('2')
        out = out.view(m_batchsize,C,width,height)
        out = self.gamma*out + x
        return out, attention

class ADNet(nn.Module):
    def __init__(self, channels, num_of_layers=15):
        super(ADNet, self).__init__()
        kernel_size = 3
        padding = 1
        features = 64
        groups =1
        layers = []
        kernel_size1 = 1
        '''
        #self.gamma = nn.Parameter(torch.zeros(1))
        '''
        self.conv1_1 = nn.Sequential(nn.Conv2d(in_channels=channels,out_channels=features,kernel_size=kernel_size,padding=padding,groups=groups,bias=False),nn.BatchNorm2d(features),nn.ReLU(inplace=True))
        self.conv1_2 = nn.Sequential(nn.Conv2d(in_channels=64,out_channels=features,kernel_size=kernel_size,padding=1,groups=groups,bias=False,dilation=1),nn.BatchNorm2d(features),nn.ReLU(inplace=True))
        # self.conv1_3 = nn.Sequential(nn.Conv2d(in_channels=features,out_channels=features,kernel_size=kernel_size,padding=1,groups=groups,bias=False),nn.BatchNorm2d(features),nn.ReLU(inplace=True))
        #self.conv1_4 = nn.Sequential(nn.Conv2d(in_channels=features,out_channels=features,kernel_size=kernel_size,padding=1,groups=groups,bias=False),nn.BatchNorm2d(features),nn.ReLU(inplace=True))
        self.conv1_5 = nn.Sequential(nn.Conv2d(in_channels=64,out_channels=features,kernel_size=kernel_size,padding=2,groups=groups,bias=False,dilation=2),nn.BatchNorm2d(features),nn.ReLU(inplace=True))
        #self.conv1_6 = nn.Sequential(nn.Conv2d(in_channels=features,out_channels=features,kernel_size=kernel_size,padding=1,groups=groups,bias=False),nn.BatchNorm2d(features),nn.ReLU(inplace=True))
        #self.conv1_7 = nn.Sequential(nn.Conv2d(in_channels=features,out_channels=features,kernel_size=kernel_size,padding=padding,groups=groups,bias=False),nn.BatchNorm2d(features),nn.ReLU(inplace=True))
        #self.conv1_8 = nn.Sequential(nn.Conv2d(in_channels=features,out_channels=features,kernel_size=kernel_size,padding=1,groups=groups,bias=False),nn.BatchNorm2d(features),nn.ReLU(inplace=True))
        self.conv1_9 = nn.Sequential(nn.Conv2d(in_channels=64,out_channels=features,kernel_size=kernel_size,padding=4,groups=groups,bias=False,dilation=4),nn.BatchNorm2d(features),nn.ReLU(inplace=True))
        #self.conv1_10 = nn.Sequential(nn.Conv2d(in_channels=features,out_channels=features,kernel_size=kernel_size,padding=1,groups=groups,bias=False),nn.BatchNorm2d(features),nn.ReLU(inplace=True))
        #self.conv1_11 = nn.Sequential(nn.Conv2d(in_channels=features,out_channels=features,kernel_size=kernel_size,padding=1,groups=groups,bias=False),nn.BatchNorm2d(features),nn.ReLU(inplace=True))
        self.conv1_12 = nn.Sequential(nn.Conv2d(in_channels=64,out_channels=features,kernel_size=kernel_size,padding=6,groups=groups,bias=False,dilation=6),nn.BatchNorm2d(features),nn.ReLU(inplace=True))
        self.conv1_13 = nn.Sequential(nn.Conv2d(in_channels=features,out_channels=features,kernel_size=kernel_size,padding=padding,groups=groups,bias=False),nn.BatchNorm2d(features),nn.ReLU(inplace=True))
        self.conv1_14 = nn.Sequential(nn.Conv2d(in_channels=features,out_channels=features,kernel_size=kernel_size,padding=padding,groups=groups,bias=False),nn.BatchNorm2d(features),nn.ReLU(inplace=True))
        self.conv1_15 = nn.Sequential(nn.Conv2d(in_channels=features,out_channels=features,kernel_size=kernel_size,padding=1,groups=groups,bias=False),nn.BatchNorm2d(features),nn.ReLU(inplace=True))
        self.conv1_16 = nn.Conv2d(in_channels=features,out_channels=1,kernel_size=kernel_size,padding=1,groups=groups,bias=False)
        self.conv3 = nn.Conv2d(in_channels=65,out_channels=256,kernel_size=1,stride=1,padding=0,groups=1,bias=True)
        self.ReLU = nn.ReLU(inplace=True)
        self.Tanh= nn.Tanh()
        self.sigmoid = nn.Sigmoid()

        self.pconv1 = Partial_conv3(dim=64, n_div=2, forward='slicing')
        self.pconv2 = Partial_conv3(dim=64, n_div=4, forward='slicing')
        # self.pconv3 = Partial_conv3(dim=64, n_div=4, forward='split_cat')
        # self.pconv4 = Partial_conv3(dim=64, n_div=4, forward='split_cat')
        self.ffn = nn.Sequential(
            nn.Conv2d(64, 64 // 4, 1, 1, 0),
            nn.BatchNorm2d(64 // 4),
            nn.ReLU(True),

            nn.Conv2d(64 // 4, 64, 1, 1, 0),
            nn.BatchNorm2d(64),
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                # n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, (2 / (9.0 * 64)) ** 0.5)
            if isinstance(m, nn.BatchNorm2d):
                m.weight.data.normal_(0, (2 / (9.0 * 64)) ** 0.5)
                clip_b = 0.025
                w = m.weight.data.shape[0]
                for j in range(w):
                    if m.weight.data[j] >= 0 and m.weight.data[j] < clip_b:
                        m.weight.data[j] = clip_b
                    elif m.weight.data[j] > -clip_b and m.weight.data[j] < 0:
                        m.weight.data[j] = -clip_b
                m.running_var.fill_(0.01)
    def _make_layers(self, block,features, kernel_size, num_of_layers, padding=1, groups=1, bias=False):
        layers = []
        for _ in range(num_of_layers):
            layers.append(block(in_channels=features, out_channels=features, kernel_size=kernel_size, padding=padding, groups=groups, bias=bias))
        return nn.Sequential(*layers)
    def forward(self, x):
        input = x


        x_tmp = self.conv1_1(x)

        x_noise = add_gaussian_noise(x_tmp)  ###添加高斯噪声
        x_noise = add_salt_and_pepper_noise(x_noise)  ###添加椒盐噪声
        # x_noise = bandian_noise(x_tmp)  ###添加bandian噪声
        # x_noise = random_add_poisson_noise(x_tmp)  ###添加泊松噪声


        x1 = self.pconv1(x_noise)
        x1 = self.pconv2(x1)


        x1 = self.conv1_2(x1)
        # x1 = self.conv1_3(x1)
        # x1 = self.conv1_4(x1)
        x1 = self.conv1_5(x1)
        # x1 = self.conv1_6(x1)
        # x1 = self.conv1_7(x1)
        # x1t = self.conv1_8(x1)
        x1 = self.conv1_9(x1)
        # x1 = self.conv1_10(x1)
        # x1 = self.conv1_11(x1)
        x1 = self.conv1_12(x1)

        x1 = self.ffn(x1)

        # x1 = self.conv1_13(x1)
        # x1 = self.conv1_14(x1)
        # x1 = self.conv1_15(x1)
        x1 = self.conv1_16(x1)
        out1 = torch.cat([x_tmp,x1],1)
        out1 = self.Tanh(out1)
        out1 = self.conv3(out1)
        out1 = out1 * x1
        out1 = out1
        #out2 = x - out



        l1_loss_fn = nn.L1Loss()
        loss = l1_loss_fn(input, out1)
        ###上面计算损失，下面才是输出




        return out1, loss

#ISATD: 0.04/0.001
#SIRST: 0.02/0.0001
def add_gaussian_noise(x, mean=0.0, std=0.02):     #std=0.02原始   #0.1
    noise = torch.normal(mean, std, size=x.size(), device=x.device)  # 生成高斯噪声
    return x + noise

def add_salt_and_pepper_noise(x, amount=0.0001):


    # 创建与输入图像 x 相同形状的噪声图像
    noise = torch.rand_like(x)  # 在 [0, 1) 范围内生成随机数
    salt = noise < amount * 0.5  # 盐噪声，值为 1，比例为 amount * 0.5
    pepper = noise > 1 - amount * 0.5  # 椒噪声，值为 0，比例为 amount * 0.5

    # 克隆原始图像，避免直接修改原图
    noisy_image = x.clone()

    # 在随机位置添加盐噪声
    noisy_image[salt] = 1  # 盐噪声位置设为 1（白色）
    # 在随机位置添加椒噪声
    noisy_image[pepper] = 0  # 椒噪声位置设为 0（黑色）

    return noisy_image
#斑点噪声
# def bandian_noise(image):
#     h, w, c = image.shape
#     gauss = np.random.randn(h, w, c)
#     # 给图片添加speckle噪声
#     noisy_img = image + image * gauss
#     # 归一化图像的像素值
#     noisy_img = np.clip(noisy_img, a_min=0, a_max=255)
#     return noisy_img
def bandian_noise(image):
    gauss = torch.randn_like(image)  # 与 image 形状一致
    noisy_img = image + image * gauss
    noisy_img = torch.clamp(noisy_img, 0.0, 0.1)  # 保证在 [0, 1] 范围
    return noisy_img

# 添加泊松噪声
def generate_poisson_noise(img, scale=1.0, gray_noise=False):
    # Ensure the image is a float tensor between 0 and 1
    img = img.float()

    if gray_noise:
        # Convert to grayscale if necessary (assuming img has shape [C, H, W] and C == 3)
        img = img.mean(dim=0, keepdim=True)

    # Normalize the image to the range [0, 1] and calculate the number of unique values
    vals = img.view(-1).unique().size(0)
    vals = 2 ** torch.ceil(torch.log2(torch.tensor(vals, dtype=torch.float32)))

    # Generate Poisson noise
    out = torch.poisson(img * vals) / vals
    noise = out - img

    # If grayscale noise is required, repeat the noise tensor to match the original number of channels
    if gray_noise:
        noise = noise.repeat(3, 1, 1)

    return noise * scale


def random_generate_poisson_noise(img, scale_range=(0, 1.0), gray_prob=0):
    # Randomly choose scale from the range
    scale = torch.FloatTensor(1).uniform_(*scale_range).item()

    # Decide randomly whether to apply grayscale noise or not
    gray_noise = torch.rand(1).item() < gray_prob

    return generate_poisson_noise(img, scale, gray_noise)


def random_add_poisson_noise(img, scale_range=(0, 1.0), gray_prob=0):
    # Generate random Poisson noise and add it to the image
    noise = random_generate_poisson_noise(img, scale_range, gray_prob)
    return img + noise



class Partial_conv3(nn.Module):

    def __init__(self, dim, n_div, forward):
        super().__init__()
        self.dim_conv3 = dim // n_div
        self.dim_untouched = dim - self.dim_conv3
        self.partial_conv3 = nn.Conv2d(self.dim_conv3, self.dim_conv3, 3, 1, 1, bias=False)

        if forward == 'slicing':
            self.forward = self.forward_slicing
        elif forward == 'split_cat':
            self.forward = self.forward_split_cat
        else:
            raise NotImplementedError

    def forward_slicing(self, x: Tensor) -> Tensor:
        # only for inference
        x = x.clone()   # !!! Keep the original input intact for the residual connection later
        x[:, :self.dim_conv3, :, :] = self.partial_conv3(x[:, :self.dim_conv3, :, :])

        return x

    def forward_split_cat(self, x: Tensor) -> Tensor:
        # for training/inference
        x1, x2 = torch.split(x, [self.dim_conv3, self.dim_untouched], dim=1)
        x1 = self.partial_conv3(x1)
        x = torch.cat((x1, x2), 1)

        return x


