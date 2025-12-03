function L = jitterchol(A, jitter, doSym)
% jitterchol  — fast fixed-jitter Cholesky (single retry, no try/catch).
%   L = jitterchol(A)                 % default jitter = 1e-6, no symmetrize
%   L = jitterchol(A, 1e-6)           % specify jitter
%   L = jitterchol(A, 1e-6, true)     % (optional) symmetrize (A+A')/2

  if nargin < 2 || isempty(jitter), jitter = 1e-6; end
  if nargin < 3, doSym = false; end

  if doSym
    A = (A + A') * 0.5;
  end

  [L, p] = chol(A, 'lower');
  if p == 0
    return
  end

  n = size(A,1);
  d = 1:n+1:n*n;
  A(d) = A(d) + jitter;

  [L, p] = chol(A, 'lower');
  if p ~= 0
    error('jitterchol: SPD failure even after fixed jitter = %.3e', jitter);
  end
end
