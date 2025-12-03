%% DEMO_IP_MONOTONIC_2D (crash / mixing-tank, harder split)
%  Monotone in Fill Height (decreasing)
%  => monotone increasing in x2 = rescale(-FillHeight)

clear; clc; close all;
root = 'gpstuff';               % 改成你的 gpstuff 路径
run(fullfile(root, 'startup.m'));

%% ========== 1) 仿真 crash / mixing-tank 二维数据（同 CGP） ==========
rng(42,'twister');

% 训练点：下左角
n_tr = 25;
y2_tr = 6   + (8.0 - 6.0) * rand(n_tr,1);   % speed ∈ [6, 8.0]
y3_tr = 0   + (2.0 - 0.0) * rand(n_tr,1);   % height ∈ [0, 2.0]

f_true = @(y2,y3) 2.2 ...
    + 0.2*(y2 - 7.25) ...
    - 1.8 ./ (1 + exp(-3*(y3 - 1)));

Z_tr      = f_true(y2_tr, y3_tr);
Y_phys_tr = [y2_tr, y3_tr];

% 测试点：同一组 6 个
ye = [ ...
    6.0   0.0;
    6.0   2.4;
    7.0   1.5;
    7.8   2.7;
    8.5   0.0;
    8.5   2.4];

Xe_true = f_true(ye(:,1), ye(:,2));

%% ========== 2) 构造 IP 输入坐标: x1, x2 ==========
%  和 CGP 保持一致：
%    x1 = rescale(Impeller Speed)
%    x2 = rescale(-Fill Height)

s_tr     = Y_phys_tr(:,1);
h_tr     = Y_phys_tr(:,2);
s_min    = min(s_tr);   s_max    = max(s_tr);
h_raw_tr = -h_tr;       h_raw_min = min(h_raw_tr);
h_raw_max = max(h_raw_tr);

to_ip_inputs = @(S,H) [ ...
    (S - s_min)   ./ (s_max - s_min), ...
    (-H - h_raw_min) ./ (h_raw_max - h_raw_min) ...
    ];

Xtr = to_ip_inputs(s_tr, h_tr);             % 训练输入
ytr = Z_tr;                                 % 训练输出

Xte = to_ip_inputs(ye(:,1), ye(:,2));       % 测试输入
yte = Xe_true;                              % 测试真值

%% ========== 3) 定义 GP + 单调约束（IP 方法） ==========
gpcf = gpcf_sexp();                         % SE 核
lik  = lik_gaussian();                      % 高斯似然
gp   = gp_set('cf', gpcf, 'lik', lik, ...
              'jitterSigma2', 1e-6);        % 小抖动保证稳定

% 只对第 2 维 x2（= -Height）加单调递增约束
nvd = [2];
opt = optimset('TolX',1e-4,'TolFun',1e-4, ...
               'Display','off','MaxIter',100);

gp  = gp_monotonic(gp, Xtr, ytr, ...
                   'nvd',      nvd, ...
                   'nv',       25, ...      % 虚拟导数点数
                   'optimize', 'on', ...
                   'opt',      opt, ...
                   'optimf',   @fminscg);

%% ========== 4) IA 推断 + 在 6 个测试点上评估 ==========
gpia = gp_ia(gp, Xtr, ytr);

t_eval = tic;
[Ef_eval, Varf_eval] = gp_pred(gpia, Xtr, ytr, Xte);
elapsed_eval = toc(t_eval);

MSE_eval = mean((Ef_eval - yte).^2);
fprintf('IP (monotone in Height): MSE on 6 test points = %.6f\n', MSE_eval);
fprintf('IP prediction time = %.4f sec (n_test = %d)\n', ...
        elapsed_eval, size(ye,1));

%% ========== 5) 可视化：物理坐标下的 IP 曲面 ==========
g2_plot = linspace(6,   8.5, 50);   % Impeller Speed
g3_plot = linspace(0.0, 3.0, 50);   % Fill Height
[yp2, yp3] = meshgrid(g2_plot, g3_plot);
Y_phys_plot = [yp2(:), yp3(:)];

Xplot_ip = to_ip_inputs(Y_phys_plot(:,1), Y_phys_plot(:,2));  % → (x1,x2)

[Ef_plot, ~] = gp_pred(gpia, Xtr, ytr, Xplot_ip);
Zmean = reshape(Ef_plot, size(yp2));

figure;
mesh(yp2, yp3, Zmean); hold on;
scatter3(ye(:,1), ye(:,2), Xe_true, 40, 'r', 'filled');     % 测试真值
scatter3(Y_phys_tr(:,1), Y_phys_tr(:,2), Z_tr, 30, 'k', 'filled'); % 训练点
hold off; view(120,30);
xlabel('y_2 = Impeller Speed');
ylabel('y_3 = Fill Height');
zlabel('Z(y) = Liquid Velocity');
title('IP mean surface (train lower-left, monotone in Height)');
legend('IP Pred mean','Test (true)','Train points','Location','best');
grid on;
