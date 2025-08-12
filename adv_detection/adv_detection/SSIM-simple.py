import torch
import torch.nn.functional as F
from torch import Tensor
from typing import Tuple, List
from PIL import Image
import numpy as np
from torchvision import transforms

def gaussian_kernel(window_size: int, window_sigma: float) -> Tensor:
    """生成一维高斯核。

    Args:
        window_size: 高斯核的大小 (必须为正奇数)。
        window_sigma: 高斯核的标准差。

    Returns:
        一维高斯核 (Tensor)。
    """
    if isinstance(window_sigma, float) or isinstance(window_sigma, int):
        window_sigma = [window_sigma] * 2
    if isinstance(window_size, int):
        window_size = [window_size] * 2

    # 修改了这里，kernel 初始化为 torch.tensor(1.0)
    kernel = torch.tensor(1.0)
    for sigma, size in zip(window_sigma, window_size):
        x = torch.arange(size, dtype=torch.float32) - size // 2
        gauss = torch.exp(-(x**2) / float(2 * sigma**2))
        kernel = torch.outer(gauss, gauss) if kernel.ndim == 1 else kernel * gauss
    return kernel / torch.sum(kernel)


def ssim(
    img1: Tensor,
    img2: Tensor,
    data_range: float = 255.0,
    size_average: bool = True,
    win_size: int = 11,
    win_sigma: float = 1.5,
    channel: int = 3,
    K: Tuple[float, float] = (0.01, 0.03),
    nonnegative_ssim: bool = True,
) -> Tensor:
    r"""计算两张图像之间的结构相似性指数 (SSIM)。

    Args:
        img1: 第一张图像 (Tensor, 形状为 [B, C, H, W] 或 [C, H, W])。
        img2: 第二张图像 (Tensor, 形状为 [B, C, H, W] 或 [C, H, W])。
        data_range: 图像像素值的动态范围 (例如，255.0 for 8-bit images)。
        size_average: 是否对批量图像的 SSIM 值进行平均。
        win_size: 高斯核的大小 (必须为正奇数)。
        win_sigma: 高斯核的标准差。
        channel: 图像的通道数 (例如，3 for RGB)。
        K: SSIM 公式中的常数 (K1, K2)。
        nonnegative_ssim: 是否将 SSIM 值限制为非负 (0 到 1)。

    Returns:
        SSIM 值 (Tensor, 形状为 [] if size_average=True, else [B])。
    """

    if not img1.shape == img2.shape:
        raise ValueError("Input images must have the same dimensions.")
    if not len(img1.shape) == 4:
        raise ValueError("Input images must be 4-dimensional Tensors.")

    C1 = (K[0] * data_range) ** 2
    C2 = (K[1] * data_range) ** 2
    window = gaussian_kernel(win_size, win_sigma).to(img1.device) # 生成高斯核并移动到设备
    padding = win_size // 2

    mu1 = F.conv2d(img1, window.unsqueeze(0).unsqueeze(0).repeat(channel, 1, 1, 1), padding=padding, groups=channel)
    mu2 = F.conv2d(img2, window.unsqueeze(0).unsqueeze(0).repeat(channel, 1, 1, 1), padding=padding, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window.unsqueeze(0).unsqueeze(0).repeat(channel, 1, 1, 1), padding=padding, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window.unsqueeze(0).unsqueeze(0).repeat(channel, 1, 1, 1), padding=padding, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window.unsqueeze(0).unsqueeze(0).repeat(channel, 1, 1, 1), padding=padding, groups=channel) - mu1_mu2

    cs_map = (2 * sigma12 + C2) / (sigma1_sq + sigma2_sq + C2)
    ssim_map = ((2 * mu1_mu2 + C1) / (mu1_sq + mu2_sq + C1)) * cs_map

    if nonnegative_ssim:
        ssim_map = torch.relu(ssim_map)

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(dim=(-1, -2)) # 返回每个图像的平均 SSIM


if __name__ == '__main__':
    # --------------------  配置参数  --------------------
    image_path1 = 'clean.png'  # 替换为你的第一张图像路径
    image_path2 = 'adv.png'  # 替换为你的第二张图像路径
    target_size = (224, 224)   # 图像将被resize到的尺寸，确保两张图像尺寸一致 (这里修改为 224x224 与报错信息中的尺寸一致)
    data_range_value = 1.0     # 图像像素值的动态范围，这里设置为 1.0 因为我们将图像归一化到 [0, 1]

    # --------------------  图像加载和预处理  --------------------
    try:
        img_pil1 = Image.open(image_path1).convert('RGB') # 确保转换为 RGB
        img_pil2 = Image.open(image_path2).convert('RGB')
    except FileNotFoundError:
        print("错误: 图像文件未找到。请检查路径是否正确。")
        exit()

    # 转换为 NumPy 数组，并归一化到 [0, 1] 范围
    img_np1 = np.array(img_pil1) / 255.0
    img_np2 = np.array(img_pil2) / 255.0

    # 转换为 PyTorch Tensor, 并调整维度为 [B, C, H, W] (这里 B=1)
    img_tensor1 = torch.from_numpy(img_np1).permute(2, 0, 1).float().unsqueeze(0) # C, H, W -> H, W, C -> C, H, W -> B, C, H, W
    img_tensor2 = torch.from_numpy(img_np2).permute(2, 0, 1).float().unsqueeze(0)

    print("原始图像 Tensor 形状:")
    print("img_tensor1 shape:", img_tensor1.shape)
    print("img_tensor2 shape:", img_tensor2.shape)

    # --------------------  图像 Resize (统一尺寸)  --------------------
    resize_transform = transforms.Resize(target_size)

    # 应用 Resize 变换 (注意 Resize 需要输入 PIL Image 或 Tensor，这里先转为 PIL Image)
    img_tensor1_resized_pil = transforms.ToPILImage()(img_tensor1.squeeze(0)) # Tensor -> PIL
    img_tensor2_resized_pil = transforms.ToPILImage()(img_tensor2.squeeze(0)) # Tensor -> PIL

    img_tensor1_resized_pil = resize_transform(img_tensor1_resized_pil) # PIL -> Resize -> PIL
    img_tensor2_resized_pil = resize_transform(img_tensor2_resized_pil) # PIL -> Resize -> PIL

    # 转换回 Tensor
    img_tensor1_resized = transforms.ToTensor()(img_tensor1_resized_pil).unsqueeze(0) # PIL -> Tensor -> B, C, H, W
    img_tensor2_resized = transforms.ToTensor()(img_tensor2_resized_pil).unsqueeze(0) # PIL -> Tensor -> B, C, H, W

    print("\nResize 后的图像 Tensor 形状:")
    print("img_tensor1_resized shape:", img_tensor1_resized.shape)
    print("img_tensor2_resized shape:", img_tensor2_resized.shape)

    # --------------------  计算 SSIM  --------------------
    try:
        ssim_score = ssim(img_tensor1_resized, img_tensor2_resized, data_range=data_range_value)

        print(f"\n两张图像的 SSIM 分数为: {ssim_score.item():.4f}")
    except ValueError as e:
        print(f"计算 SSIM 时出错: {e}")
        print("请检查是否两张输入图像在 Resize 后仍然尺寸不一致，或者其他维度问题。")