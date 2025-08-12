function duqu(imgDataPath, save_path, high_pass_strength, filter_Q)
    % 优化的图像处理函数
    % imgDataPath: 输入图像路径
    % save_path: 保存路径
    % high_pass_strength: 高通滤波强度，推荐0.2-0.3
    % filter_Q: 高通滤波Q值，推荐80-100
    
    % 默认参数
    if nargin < 4
        filter_Q = 90;
    end
    
    if nargin < 3
        high_pass_strength = 0.25;
    end
    
    % 检查并创建保存路径
    if ~exist(save_path, 'dir')
        mkdir(save_path);
    end
    
    % 获取目录中的文件
    files = dir(fullfile(imgDataPath, '*.jpg'));
    if isempty(files)
        files = dir(fullfile(imgDataPath, '*.png'));
    end
    if isempty(files)
        files = dir(fullfile(imgDataPath, '*.jpeg'));
    end
    
    % 创建临时文件夹用于存储直方图均衡化后的图像
    temp_hist_folder = 'E:/hist';
    if ~exist(temp_hist_folder, 'dir')
        mkdir(temp_hist_folder);
    end
    
    % 处理每个图像
    for j = 1:length(files)
        image_path = fullfile(imgDataPath, files(j).name);
        disp(['处理图像: ', image_path]);
        
        % 读取图像
        f = imread(image_path);
        
        % 直方图均衡化
        hist_image = rgb_eq(f);
        
        % 保存直方图均衡化后的图像
        [~, name, ext] = fileparts(files(j).name);
        save_hist_path = fullfile(temp_hist_folder, [num2str(j), name, ext]);
        imwrite(hist_image, save_hist_path);
        
        % 使用优化的巴特沃斯高通滤波
        enhanced_image = btws(save_hist_path, filter_Q, high_pass_strength);
        
        % 保存增强后的图像
        save_btws_path = fullfile(save_path, files(j).name);
        imwrite(enhanced_image, save_btws_path);
        disp(['保存增强图像: ', save_btws_path]);
    end
    
    disp('图像处理完成');
end