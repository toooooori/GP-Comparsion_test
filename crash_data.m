% === CGP (monotone in x2) on Meuse, same split & hyper setup as Plain GP ===
gpml_root = 'CGP';                         % 改成你的 GPML/CGP 根目录
run(fullfile(gpml_root, 'startup.m'));
clear; clc; close all;

rng(0,'twister');                          % 与 Plain GP 一致的随机种子

%% 1) 读取 & 预处理 Meuse 数据（完全照抄 Plain GP 部分）
T = readtable('meuse_dist_elev_logzinc.csv');   % dist,elev,logzinc

% x1: 自由维 = rescale(elev)
% x2: 受约束维 = rescale(-dist)，表示"距河越近 logzinc 越高" ⇔ x2 单调 ↑
x1 = rescale(T.elev);
x2 = rescale(-T.dist);
Y  = [x1, x2];
X  = T.logzinc;

% 留出法划分训练/测试：70% 训练，30% 测试（与 Plain GP 完全一致）
n     = size(Y,1);
idx   = randperm(n);
n_tr  = round(0.7*n);
tr_id = idx(1:n_tr);
te_id = idx(n_tr+1:end);

y_tr = Y(tr_id,:);    X_tr = X(tr_id);    % 训练集
y_te = Y(te_id,:);    X_te = X(te_id);    % 测试集

% 评测只取少量真实测试点（论文风格）：例如 25 个
neval       = min(25, size(y_te,1));
yt_eval     = y_te(1:neval,:);             % 真实测试点输入
X_eval_true = X_te(1:neval);               % 真值

%% 2) 配置并拟合普通 GP (和 Plain GP 完全同一套设定)
meanfunc = {@meanConst};     
hyp.mean = mean(X_tr);                     % 均值初值用训练均值

covfunc  = {@covSEard};                    
hyp.cov  = [0; 0; log(std(X_tr)+1e-6)];    % log ℓ1, log ℓ2, log σ_f 初值

likfunc  = @likGauss;                      
hyp.lik  = log(std(X_tr - mean(X_tr)) + 1e-3);  % 噪声方差初值

% 拟合超参数（只用训练集）
[hyp_sol, ~, ~] = minimize(hyp, @gp, -100, @infExact, ...
    meanfunc, covfunc, likfunc, y_tr, X_tr);

%% 3) 构建候选网格，用于选取单调约束点（不计入评测时间）
ngrid_cand = 50;
p1 = linspace(min(Y(:,1)), max(Y(:,1)), ngrid_cand);  % x1 方向 (elev)
p2 = linspace(min(Y(:,2)), max(Y(:,2)), ngrid_cand);  % x2 方向 (-dist)
[yc1, yc2] = meshgrid(p1, p2);
yt_cand    = [yc1(:), yc2(:)];

%% 4) 选约束点 + 在少量真实测试点上做 CGP 预测（只计这一步时间）
% 只在第 2 维 x2 上施加单调约束
dj = 2;

t_eval = tic;
% 在候选网格里选出稀疏的单调约束点集合 yt_s
yt_s   = CGP_BS_2D(hyp_sol, X_tr, y_tr, yt_cand, dj);

% 在真实测试点 yt_eval 上，考虑约束后的后验均值/方差
[mu_eval, var_eval] = Gibbs_CGP_2D_mean( ...
    hyp_sol, X_tr, y_tr, yt_eval, yt_s, dj);
elapsed_eval = toc(t_eval);

MSE_eval = mean( (mu_eval - X_eval_true).^2 );
fprintf('[CGP (Meuse, monotone in x2)] MSE = %.6f | Time = %.3f sec | #eval = %d\n', ...
        MSE_eval, elapsed_eval, size(yt_eval,1));

%% 5) 可视化：大网格只用于画图（不计入时间）
ngrid_plot = 50;
p1_plot = linspace(min(Y(:,1)), max(Y(:,1)), ngrid_plot);
p2_plot = linspace(min(Y(:,2)), max(Y(:,2)), ngrid_plot);
[yp1, yp2] = meshgrid(p1_plot, p2_plot);
yt_plot    = [yp1(:), yp2(:)];

[mu_plot, ~] = Gibbs_CGP_2D_mean( ...
    hyp_sol, X_tr, y_tr, yt_plot, yt_s, dj);

figure;
mesh(yp1, yp2, reshape(mu_plot, ngrid_plot, ngrid_plot), 'EdgeColor','b'); hold on;
scatter3(yt_eval(:,1), yt_eval(:,2), X_eval_true, 14, 'r', 'filled'); % 真实评估点
legend('CGP mean','Test points','Location','best'); hold off;
xlabel('x_1 = rescale(elev)');
ylabel('x_2 = rescale(-dist)');
title('CGP on Meuse — monotone in x_2 only');
view(120,30);
