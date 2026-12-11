function [A, B, info] = bb_heat_target_hard(H, kind, tol, amp, bg, n_rand)
%BB_HEAT_TARGET_HARD  Space-time targets that are NOT separable in space (2D + time), by time
%   slices in factored form A{k}*B{k}' (each slice evaluated on the grid and compressed by
%   a truncated SVD, relative accuracy tol, default 1e-8):
%   'ring'     a hot ring of radius 0.3 around the centre (smoothed edges, width 0.04) whose
%              temperature rises and falls in time: radially symmetric, not aligned with
%              the axes;
%   'ellipse'  an elongated hot spot (semi-axes 0.25 and 0.06) rotating half a turn about
%              the centre: its orientation is never aligned with the axes for long;
%   'sources'  three Gaussian spots moving on different circles with different speeds.
%   amp: amplitude of the target (default 3: unreachable with |u| <= 1, so that the control
%   is u = ub almost everywhere and switches only near T; about 0.05 is reachable and the
%   control switches all over space-time). bg: constant background added to the target
%   (default 0; bg < 0 asks for cooling away from the features). info.rank: slice ranks.
%   n_rand (default 1100): for n > n_rand the slices are compressed by a randomized range
%   finder whose error is checked on the slice (the full SVD would take hours at n = 4095);
%   for n <= n_rand the full SVD, as before. info.err: relative error of each slice.
if nargin < 3 || isempty(tol), tol = 1e-8; end
if nargin < 4 || isempty(amp), amp = 3; end
if nargin < 5 || isempty(bg), bg = 0; end
if nargin < 6 || isempty(n_rand), n_rand = 1100; end
x = H.x(:); [X, Y] = ndgrid(x, x); nt = H.nt; A = cell(nt, 1); B = cell(nt, 1);
info.rank = zeros(nt, 1); info.err = zeros(nt, 1); n = numel(x);
for k = 1:nt
    s = H.t(k)/H.T;
    switch kind
        case 'ring'
            r = sqrt((X - .5).^2 + (Y - .5).^2);
            F = amp*sin(pi*s)*0.5*(tanh((r - 0.26)/0.02) - tanh((r - 0.34)/0.02));
        case 'ellipse'
            th = pi*s; c = cos(th); sn = sin(th);
            u = (X - .5)*c + (Y - .5)*sn; v = -(X - .5)*sn + (Y - .5)*c;
            F = amp*exp(-(u/0.25).^2 - (v/0.06).^2);
        case 'sources'
            % three spots on circles of radius 0.1 around three different centres, with
            % different angular speeds: they never overlap
            F = zeros(size(X)); C = [0.27 0.27; 0.73 0.27; 0.5 0.73]; w = [1 -2 3]; ph = [0 2 4];
            for q = 1:3
                cx = C(q, 1) + 0.1*cos(w(q)*pi*s + ph(q)); cy = C(q, 2) + 0.1*sin(w(q)*pi*s + ph(q));
                F = F + amp*exp(-((X - cx).^2 + (Y - cy).^2)/0.004);
            end
        otherwise
            error('bb_heat_target_hard: unknown target %s', kind);
    end
    F = F + bg;
    nF = norm(F, 'fro');
    if n <= n_rand
        [U, S, V] = svd(F); sv = diag(S); e0 = 0;
    else
        q = 64;                                   % range finder, enlarged until accurate
        while true
            [Q, ~] = qr(F*randn(n, q), 0); C = Q'*F; e0 = norm(F - Q*C, 'fro');
            if e0 <= 0.1*tol*nF || q >= n/4, break; end
            q = 2*q;
        end
        [Uc, S, V] = svd(C, 'econ'); sv = diag(S); U = Q*Uc;
    end
    tail = sqrt(flipud(cumsum(flipud(sv.^2))) + e0^2); r = max(1, nnz(tail > tol*nF));
    A{k} = U(:, 1:r).*sv(1:r)'; B{k} = V(:, 1:r); info.rank(k) = r;
    info.err(k) = sqrt(sum(sv(r+1:end).^2) + e0^2)/nF;
end
end
