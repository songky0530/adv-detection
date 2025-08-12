% 配置路径
clean_path = 'D:\Scientific Research\adv_detection\images';
adv_path = 'D:\Scientific Research\adv_detection\PGD-8';
clean_enhanced_path = 'D:\Scientific Research\adv_detection\clean_enhanced_sorted\hist_eq';
adv_enhanced_path = 'D:\Scientific Research\adv_detection\adv_enhanced_sorted\hist_eq';

% 检查并创建输出目录
if ~exist(clean_enhanced_path, 'dir')
    mkdir(clean_enhanced_path);
    disp(['创建目录: ', clean_enhanced_path]);
end

if ~exist(adv_enhanced_path, 'dir')
    mkdir(adv_enhanced_path);
    disp(['创建目录: ', adv_enhanced_path]);
end

% 设置优化的参数
% 对高通滤波进行调参: 降低强度以减少误判，清晰保留图像结构
high_pass_strength = 0.2;   % 降低高频成分的权重，减少对干净图像的影响
filter_Q = 95;              % 增加Q值，使滤波更加温和，减少误判率

% 处理干净图像
disp('开始处理干净图像...');
duqu(clean_path, clean_enhanced_path, high_pass_strength, filter_Q);

% 处理对抗样本
disp('开始处理对抗样本...');
duqu(adv_path, adv_enhanced_path, high_pass_strength, filter_Q);

disp('所有图像处理完成!');

% 显示使用的参数
disp(['高通滤波强度: ', num2str(high_pass_strength)]);
disp(['滤波器Q值: ', num2str(filter_Q)]);
disp('建议的SSIM阈值: 根据ROC分析自动确定');