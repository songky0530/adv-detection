import torch
import torch.nn.functional as F
from torch import Tensor
from typing import Tuple, List
from PIL import Image
import numpy as np
from torchvision import transforms
import os
import re
import cv2
import time
from concurrent.futures import ThreadPoolExecutor
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 或者指定其他支持中文的字体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题


def gaussian_kernel(window_size: int, window_sigma: float) -> Tensor:
    """生成一维高斯核。"""
    if isinstance(window_sigma, float) or isinstance(window_sigma, int):
        window_sigma = [window_sigma] * 2
    if isinstance(window_size, int):
        window_size = [window_size] * 2

    kernel = torch.tensor(1.0)
    for sigma, size in zip(window_sigma, window_size):
        x = torch.arange(size, dtype=torch.float32) - size // 2
        gauss = torch.exp(-(x ** 2) / float(2 * sigma ** 2))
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
    """计算两张图像之间的结构相似性指数 (SSIM)。"""
    if not img1.shape == img2.shape:
        raise ValueError("Input images must have the same dimensions.")
    if not len(img1.shape) == 4:
        raise ValueError("Input images must be 4-dimensional Tensors.")

    C1 = (K[0] * data_range) ** 2
    C2 = (K[1] * data_range) ** 2
    window = gaussian_kernel(win_size, win_sigma).to(img1.device)
    padding = win_size // 2

    mu1 = F.conv2d(img1, window.unsqueeze(0).unsqueeze(0).repeat(channel, 1, 1, 1), padding=padding, groups=channel)
    mu2 = F.conv2d(img2, window.unsqueeze(0).unsqueeze(0).repeat(channel, 1, 1, 1), padding=padding, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window.unsqueeze(0).unsqueeze(0).repeat(channel, 1, 1, 1), padding=padding,
                         groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window.unsqueeze(0).unsqueeze(0).repeat(channel, 1, 1, 1), padding=padding,
                         groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window.unsqueeze(0).unsqueeze(0).repeat(channel, 1, 1, 1), padding=padding,
                       groups=channel) - mu1_mu2

    cs_map = (2 * sigma12 + C2) / (sigma1_sq + sigma2_sq + C2)
    ssim_map = ((2 * mu1_mu2 + C1) / (mu1_sq + mu2_sq + C1)) * cs_map

    if nonnegative_ssim:
        ssim_map = torch.relu(ssim_map)

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(dim=(-1, -2))


def multi_scale_ssim(img1, img2, data_range=1.0):
    """计算多尺度SSIM"""
    # 原始尺度SSIM
    ssim_full = ssim(img1, img2, data_range=data_range)

    # 降采样到一半尺寸
    img1_half = F.interpolate(img1, scale_factor=0.5, mode='bilinear', align_corners=False)
    img2_half = F.interpolate(img2, scale_factor=0.5, mode='bilinear', align_corners=False)
    ssim_half = ssim(img1_half, img2_half, data_range=data_range)

    # 降采样到四分之一尺寸
    img1_quarter = F.interpolate(img1, scale_factor=0.25, mode='bilinear', align_corners=False)
    img2_quarter = F.interpolate(img2, scale_factor=0.25, mode='bilinear', align_corners=False)
    ssim_quarter = ssim(img1_quarter, img2_quarter, data_range=data_range)

    # 加权平均
    return 0.6 * ssim_full + 0.3 * ssim_half + 0.1 * ssim_quarter


def frequency_analysis(img1, img2):
    """计算频域特征差异"""
    # 确保输入是单通道图像
    if img1.shape[1] == 3:
        img1_gray = 0.2989 * img1[:, 0, :, :] + 0.5870 * img1[:, 1, :, :] + 0.1140 * img1[:, 2, :, :]
        img2_gray = 0.2989 * img2[:, 0, :, :] + 0.5870 * img2[:, 1, :, :] + 0.1140 * img2[:, 2, :, :]
    else:
        img1_gray = img1[:, 0, :, :]
        img2_gray = img2[:, 0, :, :]

    # 傅里叶变换
    fft1 = torch.fft.fft2(img1_gray)
    fft2 = torch.fft.fft2(img2_gray)

    # 频谱幅值
    magnitude1 = torch.abs(fft1)
    magnitude2 = torch.abs(fft2)

    # 将频谱中心化
    h, w = magnitude1.shape[-2], magnitude1.shape[-1]
    magnitude1 = torch.fft.fftshift(magnitude1, dim=(-2, -1))
    magnitude2 = torch.fft.fftshift(magnitude2, dim=(-2, -1))

    # 定义高频区域（中心区域外的部分）
    center_h, center_w = h // 2, w // 2
    radius = min(center_h, center_w) // 3  # 高频区域半径

    y_indices, x_indices = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
    y_indices = y_indices.to(img1.device)
    x_indices = x_indices.to(img1.device)

    # 计算与中心的距离
    mask = ((y_indices - center_h) ** 2 + (x_indices - center_w) ** 2) > radius ** 2

    # 计算高频区域的差异
    high_freq_diff1 = magnitude1[:, mask]
    high_freq_diff2 = magnitude2[:, mask]

    # 计算高频区域的相对差异
    rel_diff = torch.abs(high_freq_diff1 - high_freq_diff2) / (high_freq_diff1 + 1e-6)

    return rel_diff.mean()


def calculate_image_complexity(img_tensor):
    """计算图像复杂度，用于动态阈值调整"""
    # 转换为灰度并计算梯度
    if img_tensor.shape[1] == 3:
        gray = 0.2989 * img_tensor[:, 0, :, :] + 0.5870 * img_tensor[:, 1, :, :] + 0.1140 * img_tensor[:, 2, :, :]
    else:
        gray = img_tensor[:, 0, :, :]

    # 计算梯度
    dx = gray[:, :, 1:] - gray[:, :, :-1]
    dy = gray[:, 1:, :] - gray[:, :-1, :]

    # 计算梯度平均大小作为复杂度指标
    gradient_magnitude = torch.sqrt(dx.pow(2).mean() + dy.pow(2).mean())

    # 标准化到0-1范围
    normalized_complexity = torch.tanh(gradient_magnitude * 5).item()

    return normalized_complexity


def dynamic_threshold(img_tensor):
    """基于图像复杂度的动态阈值计算"""
    complexity = calculate_image_complexity(img_tensor)

    # 根据复杂度调整阈值
    if complexity > 0.8:
        return 0.58  # 复杂图像用更低阈值
    elif complexity > 0.6:
        return 0.62
    elif complexity > 0.4:
        return 0.66
    else:
        return 0.70  # 简单图像用更高阈值


def process_image_pair(original_path, enhanced_path, target_size, data_range_value, fixed_threshold=None):
    """处理单对图像并计算特征"""
    try:
        img_pil1 = Image.open(original_path).convert('RGB')
        img_pil2 = Image.open(enhanced_path).convert('RGB')
    except FileNotFoundError:
        print(f"错误: 图像文件未找到: {original_path} 或 {enhanced_path}")
        return None

    img_np1 = np.array(img_pil1) / 255.0
    img_np2 = np.array(img_pil2) / 255.0

    img_tensor1 = torch.from_numpy(img_np1).permute(2, 0, 1).float().unsqueeze(0)
    img_tensor2 = torch.from_numpy(img_np2).permute(2, 0, 1).float().unsqueeze(0)

    resize_transform = transforms.Resize(target_size)
    img_tensor1_resized_pil = transforms.ToPILImage()(img_tensor1.squeeze(0))
    img_tensor2_resized_pil = transforms.ToPILImage()(img_tensor2.squeeze(0))
    img_tensor1_resized_pil = resize_transform(img_tensor1_resized_pil)
    img_tensor2_resized_pil = resize_transform(img_tensor2_resized_pil)
    img_tensor1_resized = transforms.ToTensor()(img_tensor1_resized_pil).unsqueeze(0)
    img_tensor2_resized = transforms.ToTensor()(img_tensor2_resized_pil).unsqueeze(0)

    # 计算多尺度SSIM
    ms_ssim_score = multi_scale_ssim(img_tensor1_resized, img_tensor2_resized, data_range=data_range_value)

    # 计算频域差异
    freq_diff = frequency_analysis(img_tensor1_resized, img_tensor2_resized)

    # 计算常规SSIM (作为对比)
    regular_ssim_score = ssim(img_tensor1_resized, img_tensor2_resized, data_range=data_range_value)

    # 计算综合得分
    combined_score = 0.7 * ms_ssim_score - 0.3 * freq_diff

    # 计算动态阈值或使用固定阈值
    if fixed_threshold is None:
        threshold = dynamic_threshold(img_tensor1_resized)
    else:
        threshold = fixed_threshold

    # 判断是否为对抗样本
    is_adversarial = combined_score < threshold

    return {
        'original_path': original_path,
        'enhanced_path': enhanced_path,
        'ms_ssim': ms_ssim_score.item(),
        'freq_diff': freq_diff.item(),
        'regular_ssim': regular_ssim_score.item(),
        'combined_score': combined_score.item(),
        'threshold': threshold,
        'is_adversarial': is_adversarial,
    }


def evaluate_detection_performance(results, true_labels):
    """评估检测性能并绘制ROC曲线"""
    # 提取得分和真实标签
    scores = [r['combined_score'] for r in results]
    predictions = [1 if not r['is_adversarial'] else 0 for r in results]  # 1表示干净，0表示对抗样本

    # 计算准确率
    accuracy = sum(p == l for p, l in zip(predictions, true_labels)) / len(true_labels)

    # 计算ROC曲线
    fpr, tpr, thresholds = roc_curve(true_labels, scores)
    roc_auc = auc(fpr, tpr)

    # 找到最优阈值 (最接近左上角的点)
    optimal_idx = np.argmax(tpr - fpr)
    optimal_threshold = thresholds[optimal_idx]

    # 绘制ROC曲线
    plt.figure(figsize=(10, 8))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.scatter(fpr[optimal_idx], tpr[optimal_idx], marker='o', color='red',
                label=f'Optimal threshold: {optimal_threshold:.3f}')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.grid(True)

    # 保存ROC曲线
    plt.savefig('roc_curve.png')
    plt.close()

    return {
        'accuracy': accuracy,
        'auc': roc_auc,
        'optimal_threshold': optimal_threshold,
        'fpr': fpr,
        'tpr': tpr,
    }


if __name__ == '__main__':
    # --------------------  配置参数  --------------------
    target_size = (224, 224)
    data_range_value = 1.0
    fixed_threshold = 0.63  # 初始固定阈值，可以通过ROC分析优化
    use_dynamic_threshold = True  # 是否使用动态阈值
    max_workers = 8  # 并行处理的工作线程数

    # --------------------  指定干净图像和对抗样本图像的文件夹  --------------------
    clean_folder_path_original = r'D:\Scientific Research\Adversarial_Attacks_resnet50\Adversarial_Attacks\demos\data\imagenet100\images'  # 干净图像原始文件夹
    clean_folder_path_enhanced = r'D:\Scientific Research\adv_detection\clean_enhanced_sorted\hist_eq'  # 干净图像增强后文件夹
    adv_folder_path_original = r'D:\Scientific Research\adv_detection\PGD-8'  # 对抗样本原始文件夹
    adv_folder_path_enhanced = r'D:\Scientific Research\adv_detection\adv_enhanced_sorted\hist_eq'  # 对抗样本增强后文件夹

    # --------------------  获取图像文件列表  --------------------
    try:
        clean_image_files_original = [f for f in os.listdir(clean_folder_path_original) if os.path.isfile(
            os.path.join(clean_folder_path_original, f)) and f.lower().endswith(
            ('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tiff'))]
        clean_image_files_enhanced = [f for f in os.listdir(clean_folder_path_enhanced) if os.path.isfile(
            os.path.join(clean_folder_path_enhanced, f)) and f.lower().endswith(
            ('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tiff'))]
        adv_image_files_original = [f for f in os.listdir(adv_folder_path_original) if
                                    os.path.isfile(os.path.join(adv_folder_path_original, f)) and f.lower().endswith(
                                        ('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tiff'))]
        adv_image_files_enhanced = [f for f in os.listdir(adv_folder_path_enhanced) if
                                    os.path.isfile(os.path.join(adv_folder_path_enhanced, f)) and f.lower().endswith(
                                        ('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tiff'))]


        # 自定义排序函数
        def numerical_sort_key(filename):
            match = re.search(r'(\d+)', filename)
            if match:
                return int(match.group(1))
            return filename


        clean_image_files_original.sort(key=numerical_sort_key)
        clean_image_files_enhanced.sort(key=numerical_sort_key)
        adv_image_files_original.sort(key=numerical_sort_key)
        adv_image_files_enhanced.sort(key=numerical_sort_key)

        # 检查文件数量是否一致，并取最小数量进行比较
        num_clean_images = min(len(clean_image_files_original), len(clean_image_files_enhanced))
        num_adv_images = min(len(adv_image_files_original), len(adv_image_files_enhanced))

        if num_clean_images == 0 or num_adv_images == 0:
            print("错误: 指定的文件夹中没有找到任何图像文件。")
            exit()

        print(f"将比较前 {num_clean_images} 对干净图像和前 {num_adv_images} 对抗样本图像。")

    except FileNotFoundError:
        print("错误: 文件夹路径未找到。请检查路径是否正确。")
        exit()

    # --------------------  并行处理干净图像  --------------------
    print("\n----- 开始处理干净图像（并行处理）-----")
    clean_results = []
    clean_path_pairs = []

    for i in range(num_clean_images):
        original_path = os.path.join(clean_folder_path_original, clean_image_files_original[i])
        enhanced_path = os.path.join(clean_folder_path_enhanced, clean_image_files_enhanced[i])
        clean_path_pairs.append((original_path, enhanced_path))

    start_time = time.time()
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        clean_future_results = []
        for pair in clean_path_pairs:
            threshold = None if use_dynamic_threshold else fixed_threshold
            future = executor.submit(process_image_pair, pair[0], pair[1], target_size, data_range_value, threshold)
            clean_future_results.append(future)

        for i, future in enumerate(clean_future_results):
            result = future.result()
            if result is not None:
                clean_results.append(result)
                print(f"干净图像 {i + 1}/{num_clean_images}, 综合得分: {result['combined_score']:.4f}, " +
                      f"阈值: {result['threshold']:.4f}, 分类: {'干净图像' if not result['is_adversarial'] else '对抗样本'}")

    clean_processing_time = time.time() - start_time
    print(f"处理 {len(clean_results)} 张干净图像耗时: {clean_processing_time:.2f} 秒")

    # --------------------  并行处理对抗样本图像  --------------------
    print("\n----- 开始处理对抗样本图像（并行处理）-----")
    adv_results = []
    adv_path_pairs = []

    for i in range(num_adv_images):
        original_path = os.path.join(adv_folder_path_original, adv_image_files_original[i])
        enhanced_path = os.path.join(adv_folder_path_enhanced, adv_image_files_enhanced[i])
        adv_path_pairs.append((original_path, enhanced_path))

    start_time = time.time()
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        adv_future_results = []
        for pair in adv_path_pairs:
            threshold = None if use_dynamic_threshold else fixed_threshold
            future = executor.submit(process_image_pair, pair[0], pair[1], target_size, data_range_value, threshold)
            adv_future_results.append(future)

        for i, future in enumerate(adv_future_results):
            result = future.result()
            if result is not None:
                adv_results.append(result)
                print(f"对抗样本 {i + 1}/{num_adv_images}, 综合得分: {result['combined_score']:.4f}, " +
                      f"阈值: {result['threshold']:.4f}, 分类: {'干净图像' if not result['is_adversarial'] else '对抗样本'}")

    adv_processing_time = time.time() - start_time
    print(f"处理 {len(adv_results)} 张对抗样本耗时: {adv_processing_time:.2f} 秒")

    # --------------------  ROC曲线分析  --------------------
    print("\n----- 执行ROC曲线分析 -----")
    all_results = clean_results + adv_results
    # 1表示干净图像，0表示对抗样本
    true_labels = [1] * len(clean_results) + [0] * len(adv_results)

    roc_analysis = evaluate_detection_performance(all_results, true_labels)

    print(f"ROC分析结果:")
    print(f"最优阈值: {roc_analysis['optimal_threshold']:.4f}")
    print(f"AUC: {roc_analysis['auc']:.4f}")
    print(f"使用最优阈值的总体准确率: {roc_analysis['accuracy']:.4f}")

    # 使用ROC分析获得的最优阈值重新分类
    print("\n----- 使用最优阈值重新评估结果 -----")
    optimal_threshold = roc_analysis['optimal_threshold']

    correctly_classified_clean = 0
    incorrectly_classified_clean = 0
    correctly_classified_clean_paths = []
    incorrectly_classified_clean_paths = []

    for result in clean_results:
        if result['combined_score'] >= optimal_threshold:  # 使用优化后的阈值
            # 正确分类为干净图像
            correctly_classified_clean += 1
            correctly_classified_clean_paths.append(result['original_path'])
        else:
            # 误判为对抗样本
            incorrectly_classified_clean += 1
            incorrectly_classified_clean_paths.append(result['original_path'])

    correctly_classified_adv = 0
    incorrectly_classified_adv = 0
    correctly_classified_adv_paths = []
    incorrectly_classified_adv_paths = []

    for result in adv_results:
        if result['combined_score'] < optimal_threshold:  # 使用优化后的阈值
            # 正确分类为对抗样本
            correctly_classified_adv += 1
            correctly_classified_adv_paths.append(result['original_path'])
        else:
            # 误判为干净图像
            incorrectly_classified_adv += 1
            incorrectly_classified_adv_paths.append(result['original_path'])

    # --------------------  输出最终检测结果  --------------------
    if clean_results:
        avg_clean_combined = sum(r['combined_score'] for r in clean_results) / len(clean_results)
        avg_clean_ms_ssim = sum(r['ms_ssim'] for r in clean_results) / len(clean_results)
        avg_clean_freq_diff = sum(r['freq_diff'] for r in clean_results) / len(clean_results)
        avg_clean_regular_ssim = sum(r['regular_ssim'] for r in clean_results) / len(clean_results)

        clean_detection_rate = correctly_classified_clean / len(clean_results) if clean_results else 0
        clean_false_positive_rate = incorrectly_classified_clean / len(clean_results) if clean_results else 0

        print(f"\n----- 干净图像检测结果 (使用最优阈值 {optimal_threshold:.4f}) -----")
        print(f"平均综合得分 (干净图像): {avg_clean_combined:.4f}")
        print(f"平均多尺度SSIM (干净图像): {avg_clean_ms_ssim:.4f}")
        print(f"平均频域差异 (干净图像): {avg_clean_freq_diff:.4f}")
        print(f"平均常规SSIM (干净图像): {avg_clean_regular_ssim:.4f}")
        print(f"检测率 (干净图像): {clean_detection_rate:.4f}")
        print(f"误判率 (干净图像误判为对抗样本): {clean_false_positive_rate:.4f}")
        print(f"正确分类的干净图像数量: {correctly_classified_clean}/{len(clean_results)}")
        print(f"错误分类的干净图像数量: {incorrectly_classified_clean}/{len(clean_results)}")

        if incorrectly_classified_clean > 0:
            print("\n错误分类的干净图像路径:")
            for path in incorrectly_classified_clean_paths:
                print(f"- {path}")

    if adv_results:
        avg_adv_combined = sum(r['combined_score'] for r in adv_results) / len(adv_results)
        avg_adv_ms_ssim = sum(r['ms_ssim'] for r in adv_results) / len(adv_results)
        avg_adv_freq_diff = sum(r['freq_diff'] for r in adv_results) / len(adv_results)
        avg_adv_regular_ssim = sum(r['regular_ssim'] for r in adv_results) / len(adv_results)

        adv_detection_rate = correctly_classified_adv / len(adv_results) if adv_results else 0
        adv_false_negative_rate = incorrectly_classified_adv / len(adv_results) if adv_results else 0

        print(f"\n----- 对抗样本检测结果 (使用最优阈值 {optimal_threshold:.4f}) -----")
        print(f"平均综合得分 (对抗样本): {avg_adv_combined:.4f}")
        print(f"平均多尺度SSIM (对抗样本): {avg_adv_ms_ssim:.4f}")
        print(f"平均频域差异 (对抗样本): {avg_adv_freq_diff:.4f}")
        print(f"平均常规SSIM (对抗样本): {avg_adv_regular_ssim:.4f}")
        print(f"检测率 (对抗样本): {adv_detection_rate:.4f}")
        print(f"误判率 (对抗样本误判为干净图像): {adv_false_negative_rate:.4f}")
        print(f"正确分类的对抗样本数量: {correctly_classified_adv}/{len(adv_results)}")
        print(f"错误分类的对抗样本数量: {incorrectly_classified_adv}/{len(adv_results)}")

        if incorrectly_classified_adv > 0:
            print("\n错误分类的对抗样本路径:")
            for path in incorrectly_classified_adv_paths:
                print(f"- {path}")

    if clean_results and adv_results:
        total_images = len(clean_results) + len(adv_results)
        overall_detection_rate = (correctly_classified_clean + correctly_classified_adv) / total_images

        print(f"\n----- 总体检测结果 (使用最优阈值 {optimal_threshold:.4f}) -----")
        print(f"总体检测率: {overall_detection_rate:.4f}")
        print(f"总样本数: {total_images}")
        print(f"正确分类样本数: {correctly_classified_clean + correctly_classified_adv}")
        print(f"错误分类样本数: {incorrectly_classified_clean + incorrectly_classified_adv}")

        # 保存对比结果到CSV文件
        import csv

        with open('detection_results.csv', 'w', newline='') as csvfile:
            fieldnames = ['Image_Type', 'Path', 'Combined_Score', 'MS_SSIM', 'Regular_SSIM', 'Frequency_Diff',
                          'Threshold', 'Predicted_Class', 'True_Class', 'Correct']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()

            # 写入干净图像结果
            for result in clean_results:
                predicted_class = "干净图像" if result['combined_score'] >= optimal_threshold else "对抗样本"
                correct = (predicted_class == "干净图像")
                writer.writerow({
                    'Image_Type': '干净图像',
                    'Path': result['original_path'],
                    'Combined_Score': f"{result['combined_score']:.4f}",
                    'MS_SSIM': f"{result['ms_ssim']:.4f}",
                    'Regular_SSIM': f"{result['regular_ssim']:.4f}",
                    'Frequency_Diff': f"{result['freq_diff']:.4f}",
                    'Threshold': f"{optimal_threshold:.4f}",
                    'Predicted_Class': predicted_class,
                    'True_Class': "干净图像",
                    'Correct': correct
                })

            # 写入对抗样本结果
            for result in adv_results:
                predicted_class = "干净图像" if result['combined_score'] >= optimal_threshold else "对抗样本"
                correct = (predicted_class == "对抗样本")
                writer.writerow({
                    'Image_Type': '对抗样本',
                    'Path': result['original_path'],
                    'Combined_Score': f"{result['combined_score']:.4f}",
                    'MS_SSIM': f"{result['ms_ssim']:.4f}",
                    'Regular_SSIM': f"{result['regular_ssim']:.4f}",
                    'Frequency_Diff': f"{result['freq_diff']:.4f}",
                    'Threshold': f"{optimal_threshold:.4f}",
                    'Predicted_Class': predicted_class,
                    'True_Class': "对抗样本",
                    'Correct': correct
                })

        print(f"\n检测结果已保存到 detection_results.csv")

        # 可视化特征分布
        plt.figure(figsize=(12, 10))

        # 绘制综合得分分布
        plt.subplot(2, 2, 1)
        clean_scores = [r['combined_score'] for r in clean_results]
        adv_scores = [r['combined_score'] for r in adv_results]
        plt.hist(clean_scores, bins=30, alpha=0.5, label='干净图像')
        plt.hist(adv_scores, bins=30, alpha=0.5, label='对抗样本')
        plt.axvline(x=optimal_threshold, color='r', linestyle='--', label=f'最优阈值: {optimal_threshold:.4f}')
        plt.xlabel('综合得分')
        plt.ylabel('频数')
        plt.title('综合得分分布')
        plt.legend()
        plt.grid(True, alpha=0.3)

        # 绘制多尺度SSIM分布
        plt.subplot(2, 2, 2)
        clean_ms_ssim = [r['ms_ssim'] for r in clean_results]
        adv_ms_ssim = [r['ms_ssim'] for r in adv_results]
        plt.hist(clean_ms_ssim, bins=30, alpha=0.5, label='干净图像')
        plt.hist(adv_ms_ssim, bins=30, alpha=0.5, label='对抗样本')
        plt.xlabel('多尺度SSIM')
        plt.ylabel('频数')
        plt.title('多尺度SSIM分布')
        plt.legend()
        plt.grid(True, alpha=0.3)

        # 绘制常规SSIM分布
        plt.subplot(2, 2, 3)
        clean_regular_ssim = [r['regular_ssim'] for r in clean_results]
        adv_regular_ssim = [r['regular_ssim'] for r in adv_results]
        plt.hist(clean_regular_ssim, bins=30, alpha=0.5, label='干净图像')
        plt.hist(adv_regular_ssim, bins=30, alpha=0.5, label='对抗样本')
        plt.xlabel('常规SSIM')
        plt.ylabel('频数')
        plt.title('常规SSIM分布')
        plt.legend()
        plt.grid(True, alpha=0.3)

        # 绘制频域差异分布
        plt.subplot(2, 2, 4)
        clean_freq_diff = [r['freq_diff'] for r in clean_results]
        adv_freq_diff = [r['freq_diff'] for r in adv_results]
        plt.hist(clean_freq_diff, bins=30, alpha=0.5, label='干净图像')
        plt.hist(adv_freq_diff, bins=30, alpha=0.5, label='对抗样本')
        plt.xlabel('频域差异')
        plt.ylabel('频数')
        plt.title('频域差异分布')
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('feature_distributions.png')
        plt.close()

        print(f"特征分布图已保存到 feature_distributions.png")

        # 绘制散点图展示特征相关性
        plt.figure(figsize=(10, 8))
        plt.scatter([r['ms_ssim'] for r in clean_results], [r['freq_diff'] for r in clean_results],
                    alpha=0.6, label='干净图像', s=50, edgecolors='k', linewidths=0.5)
        plt.scatter([r['ms_ssim'] for r in adv_results], [r['freq_diff'] for r in adv_results],
                    alpha=0.6, label='对抗样本', s=50, edgecolors='k', linewidths=0.5)
        plt.xlabel('多尺度SSIM')
        plt.ylabel('频域差异')
        plt.title('多尺度SSIM与频域差异的关系')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.savefig('feature_correlation.png')
        plt.close()

        print(f"特征相关性图已保存到 feature_correlation.png")
    else:
        print("\n没有足够的样本来计算总体检测结果")