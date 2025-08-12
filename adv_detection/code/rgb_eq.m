function result = rgb_eq(img)
    % 转为灰度图像处理
    if length(size(img)) == 3
        % 将彩色图像转为灰度图
        gray_img = rgb2gray(img);
        % 对灰度图进行自适应直方图均衡化
        result = adapthisteq(gray_img, 'NumTiles', [8 8], 'ClipLimit', 0.02);
        % 扩展为三通道图像以保持格式一致
        result = cat(3, result, result, result);
    else
        % 如果已经是灰度图像
        result = adapthisteq(img, 'NumTiles', [8 8], 'ClipLimit', 0.02);
    end
end