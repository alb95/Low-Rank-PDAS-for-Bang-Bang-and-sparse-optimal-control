function [T, hist] = bb_pdas3_lowrank(S, F, beta, gamma, opts)
%BB_PDAS3_LOWRANK  Low-rank PDAS for the elliptic problem in three dimensions
%   (Section 5 of the paper, "The low-rank method in three dimensions").
%
%   [T, hist] = BB_PDAS3_LOWRANK(S, F, beta, gamma, opts)
%
%   Problem: as bb_pdas_lowrank, with the 7-point Laplacian on n^3 interior nodes. Nothing
%   of size n^3 is ever formed. The only unknown is the adjoint, stored as a tensor train
%   x | y | z with cores T.C1 (n x r1), T.C2 (r1 x n x r2), T.C3 (r2 x n); T.r are its TT
%   ranks at the rounding tolerance tol, T.r6 at relative accuracy 1e-6.
%
%   Inputs
%     S      bb_poisson3_setup(n, false)
%     F      {Fx, Fy, Fz}: CP factors of the target, y_d = sum_r Fx(:,r) o Fy(:,r) o Fz(:,r)
%     beta, gamma  as in bb_pdas_lowrank
%     opts   r_f (48), r_s (20), tol (1e-8), maxit (40), ua (-1), ub (1),
%            tol_pcg (1e-6), runs (options of bb_pattern_runs)
%
%   K^{-2} damps the sine frequency (a,b,c) by (lam_a + lam_b + lam_c)^{-2}, so only the low
%   x- and z-frequencies of the frozen control c matter. They are computed EXACTLY from the
%   runs of every z-plane: W_k = C_k'*Q_r (bb_runs_apply), Z(a,j,c) = sum_k W_k(j,a) Q(k,c).
%   One PDAS iteration:
%     (i)   read the active sets of every z-plane of p as row-wise runs (bb_pattern_runs);
%     (ii)  R = K^{-2}(P c) - K^{-1}(y_d), P = projection on the x- and z-frequencies
%           <= r_f. The target term K^{-1}(y_d) is computed once and exactly on the CP
%           factors, by an exponential sum for 1/s (relative accuracy 1e-10), in the basis
%           U = [Q_r, U_2] in x and z (U_2: the higher frequencies of the target,
%           orthonormalized); R is stored as U_x (x) I (x) U_z times a core;
%     (iii) Newton correction on the thin inactive set (a surface) with G = K^{-2}
%           projected on r_s^3 sine frequencies, solved by PCG (bb_strip3);
%     then p = R + correction, TT-rounded to relative accuracy tol (bb_tt3_round_core).
%
%   hist: struct with one entry per iteration: hist.ranks (TT ranks of p, one row per
%   iteration), hist.nI (size of the inactive set), hist.read (fraction of the n^3 entries
%   of p evaluated), hist.pcg (PCG iterations), hist.time (seconds for [steps (i)-(ii),
%   step (iii)]).
if nargin < 4 || isempty(gamma), gamma = 0; end
if nargin < 5, opts = struct(); end
n = S.n;
r_f = min(getopt(opts, 'r_f', 48), n); r_s = min(getopt(opts, 'r_s', 20), r_f);
tol = getopt(opts, 'tol', 1e-8); maxit = getopt(opts, 'maxit', 40);
ua = getopt(opts, 'ua', -1); ub = getopt(opts, 'ub', 1);
ropts = getopt(opts, 'runs', struct()); tol_pcg = getopt(opts, 'tol_pcg', 1e-6);
Qr = bb_sine_basis(n, r_f); lam = S.lam;
Lp = lam + reshape(lam(1:r_f), 1, r_f) + reshape(lam(1:r_f), 1, 1, r_f);   % (b, a, c)
[Mt, Ux, Uz] = target_term(F, lam, r_f);                   % K^{-1}(y_d), core in [Q_r, U_2]
Mp = -Mt; T = bb_tt3_round_core(Mp, Ux, Uz, tol);          % p = -K^{-1}(yd)
prev = []; stall = 0; blk = 32;
hist = struct('ranks', zeros(0, 2), 'nI', [], 'read', [], 'pcg', [], 'time', zeros(0, 2));
for it = 1:maxit
    t0 = tic;
    [A, B] = bb_tt3_slices(T);
    key = cell(n, 1); pts = cell(n, 1); shI = cell(n, 1); reads = 0; nruns = 0;
    Z = zeros(r_f*n, r_f); Wb = zeros(r_f*n, 0); kb = [];
    for k = 1:n
        Rr = bb_pattern_runs(A, B{k}, beta, gamma, ua, ub, ropts);
        key{k} = [Rr.row, Rr.j0, Rr.cat]; shI{k} = Rr.shI(:);
        reads = reads + Rr.reads; nruns = nruns + size(key{k}, 1);
        [ii, jj] = ind2sub([n n], Rr.Ilin(:)); pts{k} = [ii, jj];
        W = bb_runs_apply(Rr, Qr, true);                    % C_k' * Q_r  (n x r_f)
        Wb(:, end+1) = reshape(W', [], 1); kb(end+1) = k;   %#ok<AGROW>
        if numel(kb) == blk || k == n
            Z = Z + Wb*Qr(kb, :); Wb = zeros(r_f*n, 0); kb = [];
        end
    end
    if ~isempty(prev)
        ch = 0;
        for k = 1:n
            if ~(isequal(size(key{k}), size(prev{k})) && isequal(key{k}, prev{k}))
                ch = ch + size(setxor(key{k}, prev{k}, 'rows'), 1);
            end
        end
        if ch <= max(5, ceil(0.01*nruns)), stall = stall + 1; else, stall = 0; end
        if ch == 0 || stall >= 2, break; end
        if it == maxit, warning('%s: maxit = %d reached without convergence', mfilename, maxit); end
    end
    prev = key;
    Zh = permute(reshape(Z, r_f, n, r_f), [2 1 3]);       % (j, a, c)
    Zh = reshape(bb_sine_tr(reshape(Zh, n, [])), n, r_f, r_f);
    MR = -Mt; MR(1:r_f, :, 1:r_f) = MR(1:r_f, :, 1:r_f) + from_b(Zh./Lp.^2);   % R, core (a, j, c)
    TR = bb_tt3_round_core(MR, Ux, Uz, tol);
    t_pat = toc(t0); t0 = tic;
    [AR, BR] = bb_tt3_slices(TR); rhs = cell(n, 1); mI = 0;
    for k = 1:n
        rhs{k} = shI{k} - sum(AR(pts{k}(:,1), :).*BR{k}(pts{k}(:,2), :), 2);
        mI = mI + size(pts{k}, 1);
    end
    [~, Xh, ncg] = bb_strip3(S, pts, vertcat(rhs{:}), beta, r_s, tol_pcg);
    Mp = MR; Mp(1:r_s, :, 1:r_s) = Mp(1:r_s, :, 1:r_s) + from_b(Xh, bb_sine_basis(n, r_s));
    T = bb_tt3_round_core(Mp, Ux, Uz, tol);
    hist.ranks(end+1, :) = T.r; hist.nI(end+1) = mI; hist.read(end+1) = reads/n^3;
    hist.pcg(end+1) = ncg; hist.time(end+1, :) = [t_pat, toc(t0)];
end
T6 = bb_tt3_round_core(Mp, Ux, Uz, 1e-6); T.r6 = T6.r;
end

function [Mt, Ux, Uz] = target_term(F, lam, r_f)
% K^{-1}(yd) for yd = sum_r Fx(:,r) o Fy(:,r) o Fz(:,r): 1/s ~ sum_k w_k exp(-t_k s) on
% [3 lam_1, 3 lam_n] (trapezoidal rule as in bb_lr_setup, relative accuracy 1e-10), each term
% separable. In x (and z) the factors are written in the sine basis: the first r_f
% frequencies stay as they are (the columns of Q_r), the others are orthonormalized by a
% truncated SVD (relative 1e-12), U_x = [Q_r, Q U_x2]. Core Mt (r_f + r_x2, n, r_f + r_z2).
n = numel(lam); epsq = 1e-10; hq = 0.35;
smin = 3*lam(1); smax = 3*lam(end);
t = exp(log(epsq/smax):hq:(log(log(1/epsq)/smin) + 1)); w = hq*t;
E = exp(-lam*t);                                           % n x m
m = numel(t); rd = size(F{1}, 2);
Xh = reshape(E .* permute(bb_sine_tr(F{1}), [1 3 2]), n, m*rd);   % sine coordinates
Zh = reshape(E .* permute(bb_sine_tr(F{3}), [1 3 2]), n, m*rd);
Yp = bb_sine_tr(reshape((E.*w) .* permute(bb_sine_tr(F{2}), [1 3 2]), n, m*rd));   % y physical
[Cx, Ux] = split_basis(Xh, r_f); [Cz, Uz] = split_basis(Zh, r_f);
Mt = zeros(size(Cx, 1), n, size(Cz, 1));
for q = 1:size(Cx, 2)
    Mt = Mt + Cx(:, q) .* Yp(:, q)' .* reshape(Cz(:, q), 1, 1, []);
end
end

function [C, U] = split_basis(Xh, r_f)
% Xh (sine coordinates) = [I; 0] C(1:r_f, :) + [0; V] C(r_f+1:end, :), V orthonormal
n = size(Xh, 1);
[V, s, W] = svd(Xh(r_f+1:end, :), 'econ'); s = diag(s);
r2 = nnz(s > 1e-12*max([s(:); norm(Xh(1:r_f, :))]));
C = [Xh(1:r_f, :); diag(s(1:r2))*W(:, 1:r2)'];       % r2 = 0 if r_f = n
U = bb_sine_tr([eye(n, r_f), [zeros(r_f, r2); V(:, 1:r2)]]);
end

function M = from_b(Xh, Qb)
% (b, a, c) sine coefficients in y  ->  core (a, j, c) with y physical
[nb, ra, rc] = size(Xh);
if nargin < 2, Y = bb_sine_tr(reshape(Xh, nb, [])); else, Y = Qb*reshape(Xh, nb, []); end
M = permute(reshape(Y, [], ra, rc), [2 1 3]);
end

function v = getopt(s, f, d)
if isfield(s, f) && ~isempty(s.(f)), v = s.(f); else, v = d; end
end
