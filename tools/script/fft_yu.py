import argparse
import os
import matplotlib.pyplot as plt
from PIL import Image
from mmdet.apis import init_detector, inference_detector
import numpy as np
import numpy.fft as fft
from projects.models.ddq_fcn_head import DDQFCNHead



# 解决libiomp5.dylib冲突
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# 保存hook的字典
activation = {}


# def get_activation(name, capture_input=False):
#     """可选的capture_input参数用于捕获输入而非输出"""
#
#     def hook(module, input, output):
#         activation[name] = input[0].detach() if capture_input else output.detach()
#
#     return hook

def get_activation(name, capture_input=False):
    def hook(module, input, output):
        # 输出是一个 tuple，取第一个元素 out1
        x = input[0] if capture_input else output

        # 如果是元组，取出 out1
        if isinstance(x, tuple):
            x = x[0]
        activation[name] = x.detach()
    return hook



def parse_args():
    parser = argparse.ArgumentParser(description='PETDet Feature Visualization')
    parser.add_argument('--config',
                        default='D:\DDQ-main(2025update)\DDQ-main\projects\configs\ddq_fcn\ddq_fcn_r50_1x_sirst.py',
                        help='模型配置文件路径')
    parser.add_argument('--checkpoint',
                        default='D:\DDQ-main(2025update)\work_dir\epoch_10.pth',
                        help='模型权重路径')
    parser.add_argument('--img',
                        default='D:/Misc_24.png',
                        help='输入图像路径')
    parser.add_argument('--device', default='cuda:0', help='运行设备')
    parser.add_argument('--out-dir',
                        default='D:\\fpn_feature_vis\\bandian',
                        help='输出目录')
    return parser.parse_args()


def visualize_features(feature_map, save_path, title=None, cmap='jet'):
    """可视化特征图工具函数"""
    if len(feature_map.shape) == 4:  # [1,C,H,W]
        feature_map = feature_map[0]  # 取第一个样本

    # 对多通道特征图求均值或取特定通道
    if feature_map.shape[0] > 1:  # 多通道情况
        feature_vis = feature_map.mean(0)  # 平均所有通道
        # 或者选择特定通道：feature_vis = feature_map[channel_idx]
    else:  # 单通道情况
        feature_vis = feature_map[0]

    # 归一化
    feature_vis = (feature_vis - feature_vis.min()) / (feature_vis.max() - feature_vis.min() + 1e-8)

    plt.figure(figsize=(6, 6))
    plt.imshow(feature_vis, cmap=cmap)
    if title:
        plt.title(title)
    plt.axis('off')
    plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
    plt.close()


def main():
    args = parse_args()

    # 初始化模型
    model = init_detector(args.config, args.checkpoint, device=args.device)
    model.eval()

    # 注册hook获取hwd模块的输入特征
    model.neck[0].denoise.register_forward_hook(get_activation('hwd_input', capture_input=True))
    # 同时保留原始hook获取输出特征
    model.neck[0].denoise.register_forward_hook(get_activation('hwd_output'))

    # 执行推理
    _ = inference_detector(model, args.img)

    # 获取输入/输出特征
    denoise_input = activation['hwd_input'].cpu().numpy()  # [1,C,H,W]
    denoise_output = activation['hwd_output'].cpu().numpy()

    print(f"hwd输入特征图形状: {denoise_input.shape}")
    print(f"hwd输出特征图形状: {denoise_output.shape}")

    # 创建输出目录
    os.makedirs(args.out_dir, exist_ok=True)
    img_name = os.path.splitext(os.path.basename(args.img))[0]

    # 可视化输入特征
    visualize_features(denoise_input,
                       os.path.join(args.out_dir, f"{img_name}_NSM_input.png"),
                       " Input Features")

    # 可视化输出特征
    visualize_features(denoise_output,
                       os.path.join(args.out_dir, f"{img_name}_NSM_output.png"),
                       " Output Features")

    # 频域分析（以输入特征为例）
    freq_map_input = fft.fftshift(fft.fft2(denoise_input.mean(axis=1)[0]))  # 对通道取平均后分析
    magnitude_spectrum_input = 20 * np.log(np.abs(freq_map_input) + 1e-8)  # 对数变换增强可视化

    freq_map_output = fft.fftshift(fft.fft2(denoise_output.mean(axis=1)[0]))  # 对通道取平均后分析
    magnitude_spectrum_output = 20 * np.log(np.abs(freq_map_output) + 1e-8)  # 对数变换增强可视化

    # 可视化输入频谱
    plt.figure(figsize=(6, 6))
    plt.imshow(magnitude_spectrum_input, cmap='jet')
    plt.title(' Input Frequency Spectrum')
    plt.axis('off')
    plt.savefig(os.path.join(args.out_dir, f"{img_name}_NSM_input_fft.png"), bbox_inches='tight', pad_inches=0)
    plt.close()

    # 可视化输出频谱
    plt.figure(figsize=(6, 6))
    plt.imshow(magnitude_spectrum_output, cmap='jet')
    plt.title(' Output Frequency Spectrum')
    plt.axis('off')
    plt.savefig(os.path.join(args.out_dir, f"{img_name}_NSM_output_fft.png"), bbox_inches='tight', pad_inches=0)
    plt.close()

    plt.close()


if __name__ == '__main__':
    main()