function [enhanced_image] = btws(image_path, Q, mix_ratio)
    % 优化的巴特沃斯高通滤波器函数
    % image_path: 输入图像路径
    % Q: 巴特沃斯滤波器参数，控制截止频率
    % mix_ratio: 高通滤波结果与原图混合比例
    
    % 默认参数
    if nargin < 3
        mix_ratio = 0.3;  % 高频成分的权重
    end
    
    if nargin < 2
        Q = 85;  % 滤波器Q值
    end
    
    % 读取图像
    original_image = imread(image_path);
    
    % 确保是灰度图像
    if size(original_image, 3) == 3
        gray_image = rgb2gray(original_image);
    else
        gray_image = original_image;
    end
    
    % 进行傅里叶变换
    [M, N] = size(gray_image);
    a = fft2(double(gray_image));
    a = fftshift(a);
    
    % 计算巴特沃斯高通滤波器
    m1 = fix(M / 2); 
    n1 = fix(N / 2);
    H = zeros(M, N);
    
    for u = 1:M
        for v = 1:N
            D = sqrt((u - m1)^2 + (v - n1)^2);
            if D == 0
                H(u, v) = 0;
            else
                % 使用1.5次方，提供更温和的滤波
                H(u, v) = 1 / (1 + (Q / D)^1.5);
            end
        end
    end
    
    % 应用滤波器
    F = H .* a;
    F = ifftshift(F);
    I = abs(ifft2(F));
    
    % 正则化高通滤波结果
    high_pass = I / max(I(:)) * 255;
    
    % 混合原图和高通滤波结果
    enhanced_gray = (1 - mix_ratio) * double(gray_image) + mix_ratio * high_pass;
    
    % 确保值在0-255范围内
    enhanced_gray = max(0, min(255, enhanced_gray));
    
    % 返回增强后的灰度图像
    enhanced_image = uint8(enhanced_gray);
end