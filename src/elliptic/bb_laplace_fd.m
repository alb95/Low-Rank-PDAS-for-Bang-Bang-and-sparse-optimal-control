function S = bb_laplace_fd(n, full_grid)
%BB_LAPLACE_FD  5-point Dirichlet Laplacian on (0,1)^2 in matrix form, with fast inverse.
%   S = BB_LAPLACE_FD(n)   n x n interior nodes, h = 1/(n+1), x_i = i h.
%
%   A grid function is an n x n matrix Y, Y(i,j) ~ y(x_i, x_j). The operator is the
%   Sylvester map K(Y) = T*Y + Y*T, T = h^{-2} tridiag(-1, 2, -1). With the orthonormal
%   DST-I matrix Q (symmetric, Q*Q = I) T = Q*diag(lam)*Q, hence
%       K^{-1}(F) = Q*((Q*F*Q) ./ (lam_i + lam_j))*Q
%   (exact; the products by Q use bb_sine_tr, which picks the faster of the FFT-based DST
%   and a dense product).
%   Fields: n, h, x, Q, lam (column), L = lam + lam', K (sparse map on vec), kinv, kinv2,
%   kinv_dense, kinv2_dense (same maps with dense products by Q).
%   BB_LAPLACE_FD(n, false): only n, h, x, lam (no n x n object at all). The low-rank solver
%   runs with this reduced struct, which guarantees that it never touches the full grid.
if nargin < 2, full_grid = true; end
h = 1/(n+1); i = (1:n)';
S.n = n; S.h = h; S.x = i*h;
S.lam = 4/h^2 * sin(pi*i/(2*(n+1))).^2;
if ~full_grid, return; end
S.Q = sqrt(2/(n+1)) * sin(pi*(i*i')/(n+1));
S.lam = 4/h^2 * sin(pi*i/(2*(n+1))).^2;
S.L = S.lam + S.lam';
T = spdiags(ones(n,1)*[-1 2 -1], -1:1, n, n)/h^2;
S.K = kron(speye(n), T) + kron(T, speye(n));      % acts on Y(:) (column-major)
D = @(F) bb_sine_tr(bb_sine_tr(F).').';          % Q*F*Q, bb_sine_tr picks the faster transform
S.kinv  = @(F) D(D(F)./S.L);
S.kinv2 = @(F) D(D(F)./S.L.^2);
Dd = @(F) S.Q*F*S.Q;                       % the same with dense products, O(n^3) but BLAS 3:
S.kinv_dense  = @(F) Dd(Dd(F)./S.L);       % faster than the FFT-based DSTs in MATLAB for
S.kinv2_dense = @(F) Dd(Dd(F)./S.L.^2);    % n up to about 1000 (ex02 times both)
end
