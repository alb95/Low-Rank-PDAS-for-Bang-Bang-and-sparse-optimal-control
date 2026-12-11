function S = bb_varcoef_setup(n, kappa, kind, full_grid)
%BB_VARCOEF_SETUP  2D Dirichlet problem -div(a grad y) = u with a NON-separable coefficient
%   a(x,y) = 1 + kappa*phi(x,y), 5-point finite volumes (a at the edge midpoints):
%       K_a(Y) = Dx'*(Ax .* (Dx*Y)) + (Ay .* (Y*Dy'))*Dy,
%   Dx = Dy: (n+1) x n differences / h, Ax(e,j) = a(x_{e+1/2}, x_j), Ay(i,e) = a(x_i, x_{e+1/2}).
%   kind = 'inclusions' (default): a disk (centre (.35,.6), radius .18) and a rotated
%   ellipse (centre (.68,.35), semi-axes .22 x .09, at 35 degrees), smoothed edges: material
%   with conductivity 1+kappa inside, 1 outside (kappa = 4: a ratio of 5).
%   The coefficient enters only through low-rank factors of phi (truncated SVD, relative
%   tolerance phi_tol = 1e-4, far below any uncertainty on material data; the reference uses the same truncated coefficient, so both
%   solve the same discrete problem):
%   Ax = 1 + kappa*PAx*PBx', so K_a acts on factored matrices exactly (bb_ka_apply).
%   Fields: those of bb_lr_setup(bb_laplace_fd(n, false)) (constant-coefficient exponential
%   sum), Eprec (a cheaper exponential sum, accuracy 1e-4, used as preconditioner), D, kappa, PAx, PBx, PAy, PBy, amin, amax; with full_grid
%   also the sparse K_a and the handles kinv, kinv2 (sparse Cholesky, reference).
if nargin < 3 || isempty(kind), kind = 'inclusions'; end
if nargin < 4, full_grid = false; end
phi_tol = 1e-4;
S = bb_lr_setup(bb_laplace_fd(n, false));
Sp = bb_lr_setup(bb_laplace_fd(n, false), 1e-4, 0.7); S.Eprec = Sp.E; S.prec_err = Sp.quad_err;   % cheap K_0^{-1} for the PCG
h = S.h; x = S.x(:); xm = ((0:n)' + 0.5)*h;               % edge midpoints
e = ones(n+1, 1); D = spdiags([-e e], [-1 0], n+1, n)/h;    % (D*y)_e = (y_{e+1} - y_e)/h, y_0 = y_{n+1} = 0
S.D = D; S.kappa = kappa;
phi = @(X, Y) inclusions(X, Y, kind);
[Xe, Yj] = ndgrid(xm, x); [PAx, PBx] = lowrank(phi(Xe, Yj), phi_tol);
[Xi, Ye] = ndgrid(x, xm); [PAy, PBy] = lowrank(phi(Xi, Ye), phi_tol);
S.PAx = PAx; S.PBx = PBx; S.PAy = PAy; S.PBy = PBy;
S.amin = 1 + kappa*min(min(PAx*PBx')); S.amax = 1 + kappa*max(max(PAx*PBx'));
S.phi_rank = [size(PAx, 2), size(PAy, 2)];
if full_grid
    Ax = 1 + kappa*(PAx*PBx'); Ay = 1 + kappa*(PAy*PBy');
    I = speye(n);
    Kx = kron(I, D)'*spdiags(Ax(:), 0, (n+1)*n, (n+1)*n)*kron(I, D);      % x-direction (vec, x fastest)
    Ky = kron(D, I)'*spdiags(reshape(Ay, [], 1), 0, n*(n+1), n*(n+1))*kron(D, I);
    S.K = Kx + Ky;
    [L, flag, P] = chol(S.K, 'lower', 'vector');
    if flag ~= 0, error('bb_varcoef_setup: K_a not positive definite'); end
    S.kinv = @(F) solve(L, P, F, n);
    S.kinv2 = @(F) solve(L, P, solve(L, P, F, n), n);
    S.Kfull = @(Y) reshape(S.K*Y(:), n, n);
end
end

function X = solve(L, P, F, n)
f = F(:); z = zeros(size(f)); z(P) = L'\(L\f(P)); X = reshape(z, n, n);
end

function [A, B] = lowrank(M, tol)
[U, s, V] = svd(M, 'econ'); s = diag(s);
tail = sqrt(flipud(cumsum(flipud(s.^2)))); r = max(1, nnz(tail > tol*norm(s)));
A = U(:, 1:r).*s(1:r)'; B = V(:, 1:r);
end

function F = inclusions(X, Y, kind)
sm = @(d) 0.5*(1 - tanh(d/0.05));
switch kind
    case 'inclusions'
        d1 = sqrt((X - .35).^2 + (Y - .6).^2) - .18;
        th = 35*pi/180; u = (X - .68)*cos(th) + (Y - .35)*sin(th); v = -(X - .68)*sin(th) + (Y - .35)*cos(th);
        d2 = (sqrt((u/.22).^2 + (v/.09).^2) - 1)*.09;
        F = max(sm(d1), sm(d2));
    otherwise
        error('bb_varcoef_setup: unknown coefficient %s', kind);
end
end
