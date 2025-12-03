% DEMO_MONOTONIC_2D  Fit a 2D GP with monotonicity in x2 only
root = 'gpstuff';
run(fullfile(root, 'startup.m'));

%% 1. Generate training data
tic;
rng(0);
n   = 50;
X   = rand(n,2);
x1  = X(:,1); x2 = X(:,2);
%f_true = 1./(1+exp(-10*(x1-0.4))) + 1./(1+exp(-10*(x2-0.6)));
f_true = exp(x1) + x2 + sin(20*x2 - 10)./20;
sigma   = 0.5;
y_obs   = f_true + sigma*randn(n,1);

gpcf=gpcf_sexp();
lik=lik_gaussian();
gp=gp_set('cf', gpcf, 'lik', lik, 'jitterSigma2', 1e-6);

% 3. Enforce monotonicity only in the second input dimension (x2)
nvd = [2];  % constrain x2
opt = optimset('TolX',1e-4,'TolFun',1e-4,'Display','off','MaxIter',100);
gp = gp_monotonic(gp, X, y_obs, ...
                  'nvd',      nvd, ...
                  'nv',       20, ...
                  'optimize', 'on', ...
                  'opt',      opt, ...
                  'optimf',   @fminscg);

%% 4. CCD inference
gpia = gp_ia(gp, X, y_obs);

%% 4.1 少量"真实测试点"用于评估（计时只覆盖这一步）
% 方式A：小稀疏网格（例如 5×5=25 点）
ge = linspace(0.1, 0.9, 5);
[xe1, xe2] = meshgrid(ge, ge);
Xeval = [xe1(:), xe2(:)];

t_eval = tic;
[Ef_eval, Varf_eval] = gp_pred(gpia, X, y_obs, Xeval);
elapsed_eval = toc(t_eval);

%y_true_eval = 1./(1+exp(-10*(Xeval(:,1)-0.4))) + 1./(1+exp(-10*(Xeval(:,2)-0.6)));
y_true_eval = exp(Xeval(:,1)) + Xeval(:,2) + sin(20*Xeval(:,2) - 10)./20;
MSE_eval = mean( (Ef_eval - y_true_eval).^2 );
fprintf('[Eval-only] MSE = %.6f | Time = %.3f sec | #eval = %d\n', MSE_eval, elapsed_eval, size(Xeval,1));

%% 5. 可视化：大网格仅用于画图（不计时、不参与MSE）
ngrid_plot = 50;
[x1g,x2g] = meshgrid(linspace(0,1,ngrid_plot), linspace(0,1,ngrid_plot));
Xplot     = [x1g(:), x2g(:)];
[Ef_plot, ~] = gp_pred(gpia, X, y_obs, Xplot);  % 单独执行，不计时

figure;
Zmean = reshape(Ef_plot, ngrid_plot, ngrid_plot);
mesh(x1g, x2g, Zmean, 'EdgeColor','b'); hold on;
%Ztrue = reshape(1./(1+exp(-10*(x1g-0.4))) + 1./(1+exp(-10*(x2g-0.6))), ngrid_plot, ngrid_plot);
Ztrue = reshape(exp(x1g) + x2g + sin(20*x2g - 10)./20, ngrid_plot, ngrid_plot);
mesh(x1g, x2g, Ztrue, 'EdgeColor', 'r');
legend('Predicted mean', 'True function', 'Location', 'Best'); hold off;

