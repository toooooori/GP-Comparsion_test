%% DEMO: mixing-tank 上的普通 GP (no monotonicity)
% 对照原文 Figure 中的 (a) GP without Monotonicity

clear; clc; close all;
gpml_root = 'CGP';                 % 换成你的 GPML 路径
run(fullfile(gpml_root, 'startup.m'));

rng(42,'twister');

%% 1) 仿真 crash / mixing-tank 数据（加噪声 + harder split）

% 物理变量：
%   y2 = Impeller Speed  ∈ [6, 8.5]
%   y3 = Fill Height     ∈ [0, 3]
%
% 真函数：
f_true = @(y2,y3) 2.2 ...
    + 0.2*(y2 - 7.25) ...                 % speed 小斜坡
    - 1.8 ./ (1 + exp(-3*(y3 - 1)));      % height 方向 S 型下降

% ---------- 1.1 训练点：只在左下角 ----------
n_tr = 25;
y2_tr = 6   + (8.0 - 6.0) * rand(n_tr,1);   % speed ∈ [6, 8.0]
y3_tr = 0   + (1.7 - 0.0) * rand(n_tr,1);   % height ∈ [0, 1.7]，故意留出高液位外推

Z_tr_true = f_true(y2_tr, y3_tr);

% 中等噪声：让普通 GP 更容易"非单调"
sigma_eps = 0.5;
eps_tr    = sigma_eps * randn(n_tr,1);
Z_tr      = Z_tr_true + eps_tr;            % 训练观测值（有噪声）

Y_phys_tr = [y2_tr, y3_tr];

% ---------- 1.2 少量测试点（原文红点） ----------
ye = [ ...
    6.0   0.0;
    6.0   2.4;
    7.0   1.5;
    7.8   2.7;
    8.5   0.0;
    8.5   2.4];

Xe_true = f_true(ye(:,1), ye(:,2));

%% 2) 构造 GP 使用的输入坐标 (x1,x2)
%   x1 = rescale(Impeller Speed)
%   x2 = rescale(-Fill Height)

s_tr   = Y_phys_tr(:,1);
h_tr   = Y_phys_tr(:,2);
s_min  = min(s_tr);  s_max = max(s_tr);
h_raw_tr  = -h_tr;
h_raw_min = min(h_raw_tr);
h_raw_max = max(h_raw_tr);

to_inputs = @(S,H) [ ...
    (S - s_min) ./ (s_max - s_min), ...
    (-H - h_raw_min) ./ (h_raw_max - h_raw_min) ...
    ];

x_tr = to_inputs(s_tr, h_tr);          % 训练输入
x_te = to_inputs(ye(:,1), ye(:,2));    % 测试输入

%% 3) 普通 GP 超参（不做优化，故意给短的 ell2 方便"乱拐"）

meanfunc = {@meanConst};
covfunc  = {@covSEard};
likfunc  = {@likGauss};

hyp.mean = 0;
hyp.cov  = [0; 0; 0];   % [ell1; ell2; sf] —— ell2 很短
hyp.lik  = 0;

% 不调用 minimize，直接用这组超参
hyp_gp = hyp;

%% 4) 测试点 MSE（数值参考）

[Ef_te, ~] = gp(hyp_gp, @infExact, meanfunc, covfunc, likfunc, ...
                x_tr, Z_tr, x_te);
mse_te = mean((Ef_te - Xe_true).^2);
fprintf('GP MSE on 6 test points = %.6f\n', mse_te);

%% 5) 在整网格上画 GP 曲面

g2_plot = linspace(6,   8.5, 50);   % Impeller Speed
g3_plot = linspace(0.0, 3.0, 50);   % Fill Height
[yp2, yp3] = meshgrid(g2_plot, g3_plot);
Y_phys_plot = [yp2(:), yp3(:)];
x_plot = to_inputs(Y_phys_plot(:,1), Y_phys_plot(:,2));

[Ef_plot, ~] = gp(hyp_gp, @infExact, meanfunc, covfunc, likfunc, ...
                  x_tr, Z_tr, x_plot);
Z_gp_mean = reshape(Ef_plot, size(yp2));

figure;
mesh(yp2, yp3, Z_gp_mean); hold on;
scatter3(ye(:,1), ye(:,2), Xe_true, 40, 'r', 'filled');            % 测试真值
scatter3(Y_phys_tr(:,1), Y_phys_tr(:,2), Z_tr, 30, 'k', 'filled'); % 有噪声训练点
hold off; view(120,30);
xlabel('y_3 = Fill Height');
ylabel('y_2 = Impeller Speed');
zlabel('Z(y) = Liquid Velocity');
title('(a) GP without Monotonicity');
legend('GP mean','Test (true)','Train (noisy)','Location','best');
grid on;
