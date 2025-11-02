import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms


# 读取本地图片并转换为张量
def load_image(image_path):
    # 使用 PIL 读取图片
    image = Image.open(image_path).convert('L')  # 转换为灰度图
    # 转换为 PyTorch 张量
    transform = transforms.ToTensor()
    image_tensor = transform(image)
    return image_tensor


# 添加高斯噪声
def add_gaussian_noise(x, mean=0.0, std=0.05):     #0.1
    noise = torch.normal(mean, std, size=x.size(), device=x.device)  # 生成高斯噪声
    return x + noise


# 添加椒盐噪声
def add_salt_and_pepper_noise(x, amount=0.05):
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



# 添加非均匀性噪声（模拟为像素乘以高斯扰动）
def bandian_noise(image):
    h, w, c = image.shape
    gauss = np.random.randn(h, w, c)
    # 给图片添加speckle噪声
    noisy_img = image + image * gauss
    # 归一化图像的像素值
    noisy_img = np.clip(noisy_img, a_min=0, a_max=255)
    return noisy_img


# 显示图像
def show_images_side_by_side(images, titles):
    # 创建一个1行3列的子图
    # fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    fig, axs = plt.subplots(1, len(images), figsize=(5 * len(images), 5))

    for i, ax in enumerate(axs):
        image = images[i].squeeze(0)  # 去掉通道维度
        ax.imshow(image.cpu().detach().numpy(), cmap='gray')
        ax.set_title(titles[i])
        ax.axis('off')

    plt.tight_layout()
    plt.show()


# 主程序
if __name__ == "__main__":
    # 本地图片路径
    #image_path = 'data1_108.bmp'  # 替换为你的图片路径
    image_path = 'Misc_120.png'
    # 读取图片并转换为张量
    image = load_image(image_path)

    # 批量生成高斯噪声和椒盐噪声
    image_noisy_gaussian = add_gaussian_noise(image, mean=0.0, std=0.1)    #std=0.04
    image_noisy_sp = add_salt_and_pepper_noise(image, amount=0.1)

    img_poisson = random_add_poisson_noise(image)
    img_nonuniform = bandian_noise(image)

    # 显示三张图：原图，高斯噪声图，椒盐噪声图
    show_images_side_by_side([image, image_noisy_gaussian, image_noisy_sp, img_poisson, img_nonuniform],
                             ["Original Image", "Image with Gaussian Noise", "Image with Salt and Pepper Noise",
                                    "Image with Poisson Noise", "Image with Nonuniform Noise"])
