function S = bb_poisson3_setup(n, full_grid)
%BB_POISSON3_SETUP  7-point Dirichlet Laplacian on (0,1)^3, n^3 interior nodes, h = 1/(n+1).
%   Grid functions are n x n x n arrays (mode 1 = x, 2 = y, 3 = z). In the sine basis
%   (DST-I in every mode, bb_sine_tr) K is diagonal with entries lam_i + lam_j + lam_k, so
%       K^{-1}(F) = Q3((Q3 F) ./ (lam_i + lam_j + lam_k)),   Q3 = DST in all three modes.
%   Fields: n, h, x, lam; with full_grid (default true) also L3 (n x n x n eigenvalues),
%   kinv, kinv2, dst3 (FFT based, no matrix stored). The struct works with bb_pdas_full,
%   which is dimension independent.
if nargin < 2, full_grid = true; end
S = bb_laplace_fd(n, false);
if ~full_grid, return; end
S.L3 = S.lam + S.lam' + reshape(S.lam, 1, 1, n);
S.dst3 = @dst3;
S.kinv  = @(F) dst3(dst3(F)./S.L3);
S.kinv2 = @(F) dst3(dst3(F)./S.L3.^2);
end

function X = dst3(X)
n = size(X, 1);
X = reshape(bb_sine_tr(reshape(X, n, [])), n, n, n);           % mode 1
X = permute(X, [2 1 3]);
X = permute(reshape(bb_sine_tr(reshape(X, n, [])), n, n, n), [2 1 3]);   % mode 2
X = permute(X, [3 2 1]);
X = permute(reshape(bb_sine_tr(reshape(X, n, [])), n, n, n), [3 2 1]);   % mode 3
end
