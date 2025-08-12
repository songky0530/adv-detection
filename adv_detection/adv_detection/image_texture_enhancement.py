import os
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
import re  # 导入正则表达式库，用于更灵活地提取文件名中的数字

def histogram_equalization(img):
    """
    对RGB图像进行通道独立的直方图均衡化 (全局直方图均衡化).
    模仿rgb_eq.m中的效果，但这里使用全局直方图均衡化，而非MATLAB的adapthisteq (自适应直方图均衡化).
    如果需要更精细的纹理增强，可以考虑实现CLAHE (对比度受限的自适应直方图均衡化)。

    参数:
        img (PIL.Image.Image): 输入RGB图像.

    返回:
        PIL.Image.Image: 直方图均衡化后的RGB图像.
    """
    if img.mode != 'RGB':
        return img  # 如果不是RGB图像，则直接返回

    r, g, b = img.split()
    r_eq = Image.fromarray(global_hist_equalization(np.array(r)))
    g_eq = Image.fromarray(global_hist_equalization(np.array(g)))
    b_eq = Image.fromarray(global_hist_equalization(np.array(b)))

    return Image.merge('RGB', (r_eq, g_eq, b_eq))

def global_hist_equalization(channel):
    """
    对单通道图像进行全局直方图均衡化.

    参数:
        channel (numpy.ndarray): 单通道图像 (例如，R, G, 或 B 通道).

    返回:
        numpy.ndarray: 直方图均衡化后的单通道图像.
    """
    hist, bins = np.histogram(channel.flatten(), 256, [0, 256])
    cdf = hist.cumsum()
    cdf_normalized = cdf * hist.max() / cdf.max() # 归一化CDF (虽然这一步在后续会被重新映射到0-255，但可以保留)

    cdf_m = np.ma.masked_equal(cdf, 0) # 排除 CDF 为 0 的像素，避免除零错误
    cdf_m = (cdf_m - cdf_m.min()) * 255 / (cdf_m.max() - cdf_m.min()) # 将 CDF 值映射到 0-255 范围
    cdf_final = np.ma.filled(cdf_m, 0).astype('uint8') # 将 masked 数组填充为 0，并转换为 uint8

    return cdf_final[channel.flatten()].reshape(channel.shape) # 使用 CDF 作为查找表进行像素值映射


def butterworth_high_pass_filter(image, cutoff_frequency, order=2):
    """
    应用巴特沃斯高通滤波器到RGB图像的每个通道.
    模仿 btws.m 中的巴特沃斯高通滤波器实现.

    参数:
        image (PIL.Image.Image): 输入RGB图像.
        cutoff_frequency (float): 截止频率 (对应 MATLAB 代码中的 Q).
        order (int): 巴特沃斯滤波器的阶数，默认为2 (与 MATLAB 代码一致).

    返回:
        PIL.Image.Image: 巴特沃斯滤波后的RGB图像.
    """
    if image.mode != 'RGB':
        return image  # 如果不是RGB图像，则直接返回

    np_img = np.array(image).astype(np.float32) / 255.0 # 归一化到 0-1，方便后续计算
    channels = []
    for i in range(3): # 对R, G, B三个通道分别处理
        channel = np_img[:, :, i]
        tensor_channel = torch.from_numpy(channel).float()

        # 傅里叶变换
        fft_channel = torch.fft.fft2(tensor_channel)
        fft_shifted = torch.fft.fftshift(fft_channel)

        # 创建巴特沃斯高通滤波器
        rows, cols = tensor_channel.shape
        center_row, center_col = rows // 2, cols // 2
        filter_ = torch.zeros_like(tensor_channel)
        for u in range(rows):
            for v in range(cols):
                distance = np.sqrt((u - center_row)**2 + (v - center_col)**2)
                if distance == 0:
                    filter_[u, v] = 0 # 避免除零错误，中心频率设为0
                else:
                    filter_[u, v] = 1 / (1 + (cutoff_frequency / distance)**(2 * order)) # 巴特沃斯高通滤波器公式

        # 应用滤波器
        filtered_fft_shifted = filter_ * fft_shifted
        filtered_fft_shifted = torch.nan_to_num(filtered_fft_shifted, nan=0.0, posinf=0.0, neginf=0.0) # 处理可能的NaN/Inf值
        filtered_fft = torch.fft.ifftshift(filtered_fft_shifted)
        # 逆傅里叶变换
        ifft_channel = torch.fft.ifft2(filtered_fft).abs()

        channels.append(ifft_channel.numpy())

    # 合并通道并转换回PIL图像
    filtered_image_np = np.stack(channels, axis=-1)
    filtered_image_np = np.clip(filtered_image_np * 255.0, 0, 255).astype(np.uint8) # 反归一化并裁剪到 0-255
    return Image.fromarray(filtered_image_np)

def get_numeric_order(filename):
    """
    从文件名中提取数字编号用于排序。
    使用正则表达式查找文件名开头的数字，如果找不到数字，则返回文件名本身用于排序。
    """
    match = re.match(r'^(\d+)', filename) # 匹配文件名开头的数字
    if match:
        return int(match.group(1)) # 返回提取到的数字 (整数类型)
    else:
        return filename # 如果文件名开头没有数字，则返回文件名本身，进行默认的字符串排序

def process_images(image_dir_path, save_dir_path, cutoff_freq=57):
    """
    遍历指定图像目录下的所有图像，进行直方图均衡化和巴特沃斯滤波，并保存结果.
    **处理顺序按照文件名中的数字编号排序。**  <-- 新增注释：说明处理顺序
    模仿 duqu.m 和 main_2.m 的处理流程.

    参数:
        image_dir_path (str): 输入图像目录路径.
        save_dir_path (str): 输出图像保存目录路径.
        cutoff_freq (float): 巴特沃斯滤波器的截止频率.
    """
    if not os.path.exists(save_dir_path):
        os.makedirs(save_dir_path, exist_ok=True) # 创建保存目录，如果不存在

    image_names = [f for f in os.listdir(image_dir_path) if os.path.isfile(os.path.join(image_dir_path, f)) and f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))] # 获取所有图片文件名

    # 对文件名进行排序，按照文件名的数字编号  <-- 新增注释：说明排序目的
    sorted_image_names = sorted(image_names, key=get_numeric_order) # 使用自定义的排序 key  <-- 新增注释：说明使用自定义排序键

    for img_name in sorted_image_names: # 遍历排序后的文件名列表  <-- 新增注释：说明遍历排序后的列表
        image_path = os.path.join(image_dir_path, img_name)
        try:
            img = Image.open(image_path).convert('RGB') # 打开图像并转换为RGB模式
            print(f"Processing image: {image_path}")

            # 直方图均衡化
            hist_eq_image = histogram_equalization(img)
            hist_eq_save_dir = os.path.join(save_dir_path, "hist_eq") # 创建直方图均衡化结果的子目录
            os.makedirs(hist_eq_save_dir, exist_ok=True)
            hist_eq_save_path = os.path.join(hist_eq_save_dir, img_name)
            hist_eq_image.save(hist_eq_save_path)
            print(f"Saved histogram equalized image: {hist_eq_save_path}")

            # 巴特沃斯滤波 (在直方图均衡化后的图像上进行)
            btws_image = butterworth_high_pass_filter(hist_eq_image, cutoff_freq) # 注意这里输入的是直方图均衡化后的图像
            btws_save_dir = os.path.join(save_dir_path, "btws") # 创建巴特沃斯滤波结果的子目录
            os.makedirs(btws_save_dir, exist_ok=True)
            btws_save_path = os.path.join(btws_save_dir, img_name)
            btws_image.save(btws_save_path)
            print(f"Saved Butterworth filtered image: {btws_save_path}")

        except Exception as e:
            print(f"Error processing image {image_path}: {e}")


if __name__ == '__main__':
    # 干净图像路径和输出路径
    clean_image_dir = r"D:\Scientific Research\Adversarial_Attacks_resnet50\Adversarial_Attacks\demos\data\imagenet100\images"
    clean_save_dir = r"D:\Scientific Research\adv_detection\clean_enhanced_sorted" # 修改了保存目录名称，以区分排序版本

    # 对抗样本图像路径和输出路径
    adv_image_dir = r"D:\Scientific Research\adv_detection\FGSM-2"
    adv_save_dir = r"D:\Scientific Research\adv_detection\adv_enhanced_sorted" # 修改了保存目录名称，以区分排序版本

    cutoff_frequency = 57 # 巴特沃斯滤波器的截止频率，与 MATLAB 代码一致

    print("Processing clean images...")
    process_images(clean_image_dir, clean_save_dir, cutoff_frequency)
    print("Clean image processing completed.\n")

    print("Processing adversarial images...")
    process_images(adv_image_dir, adv_save_dir, cutoff_frequency)
    print("Adversarial image processing completed.")

    print("All processing finished.")