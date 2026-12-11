function [A, B, hist] = bb_pdas_lowrank_ka(S, ydA, ydB, beta, gamma, opts)
%BB_PDAS_LOWRANK_KA  Low-rank PDAS (as bb_pdas_lowrank) for an operator that is not a
%   Kronecker sum: -div(a grad y) = u with the coefficient a of bb_varcoef_setup
%   (Section 7 of the paper, "Where the method stops paying off").
%
%   [A, B, hist] = BB_PDAS_LOWRANK_KA(S, ydA, ydB, beta, gamma, opts)
%
%   The fast inverse of the Laplacian is replaced by a low-rank preconditioned CG
%   (bb_lr_pcg: K_a applied on the factors, constant-coefficient exponential sum as
%   preconditioner). Step (ii) projects the frozen control on the first r_f sines, as in
%   bb_pdas_lowrank, and applies K_a^{-2} by two low-rank PCG solves. Step (iii) uses the
%   Galerkin matrix Kr of K_a on the first r_s x r_s sine modes (bb_ka_galerkin),
%   G = K_a^{-2} ~ Q Kr^{-2} Q' on the inactive set: an approximation (exact for a = 1)
%   that only affects the Newton correction.
%   opts: r_f (48), r_s (20), tol (1e-8, rounding of p), pcg_tol (1e-7), pcg_ttol (1e-9,
%   rounding inside PCG), maxit (40), ua (-1), ub (1), runs.
%   hist: struct, one entry per iteration: hist.rank_p, hist.nI, hist.read, hist.pcg (PCG
%   iterations of the two solves), hist.time (seconds).
if nargin < 5 || isempty(gamma), gamma = 0; end
if nargin < 6, opts = struct(); end
tol = getopt(opts, 'tol', 1e-8);
ptol = getopt(opts, 'pcg_tol', 1e-7); pttol = getopt(opts, 'pcg_ttol', 1e-9);
maxit = getopt(opts, 'maxit', 40); ua = getopt(opts, 'ua', -1); ub = getopt(opts, 'ub', 1);
ropts = getopt(opts, 'runs', struct()); r_s = min(getopt(opts, 'r_s', 20), S.n);
n = S.n;
r_f = min(getopt(opts, 'r_f', 48), n); Qf = bb_sine_basis(n, r_f);
Kr = bb_ka_galerkin(S, r_s); L = chol(Kr, 'lower'); Qr = bb_sine_basis(n, r_s);
[KA, KB] = bb_lr_pcg(S, ydA, ydB, ptol, 300, pttol);       % K_a^{-1}(yd)
A = -KA; B = KB; prev = []; stall = 0;
hist = struct('rank_p', [], 'nI', [], 'read', [], 'pcg', [], 'time', []);
for it = 1:maxit
    t0 = tic;
    Rr = bb_pattern_runs(A, B, beta, gamma, ua, ub, ropts);
    key = [Rr.row, Rr.j0, Rr.cat]; li = Rr.Ilin; shI = Rr.shI;
    if ~isempty(prev)
        if isequal(size(key), size(prev)) && isequal(key, prev), ch = 0;
        else, ch = size(setxor(key, prev, 'rows'), 1); end
        if ch <= max(5, ceil(0.01*size(key, 1))), stall = stall + 1; else, stall = 0; end
        if ch == 0 || stall >= 2, break; end
        if it == maxit, warning('%s: maxit = %d reached without convergence', mfilename, maxit); end
    end
    prev = key;
    Cq = Qf'*bb_runs_apply(Rr, Qf);                          % c ~ Q_f (Q_f' c Q_f) Q_f'
    [Uc, sc, Vc] = svd(Cq); sc = diag(sc);
    rc = max(1, nnz(sc > tol*max(sc(1), realmin)));
    Ca = Qf*(Uc(:, 1:rc).*sc(1:rc)'); Cb = Qf*Vc(:, 1:rc);
    [Ya, Yb, i1] = bb_lr_pcg(S, Ca, Cb, ptol, 300, pttol);
    [Ra, Rb, i2] = bb_lr_pcg(S, Ya, Yb, ptol, 300, pttol);
    [Ra, Rb] = bb_round_lr([Ra, -KA], [Rb, KB], tol);       % R = K_a^{-2}(c) - K_a^{-1}(yd)
    if ~isempty(li)
        [ii, jj] = ind2sub([n n], li(:));
        rhs = shI(:) - sum(Ra(ii,:).*Rb(jj,:), 2);
        Qi = Qr(ii, :); Qj = Qr(jj, :);
        Gt = @(w) reshape(L'\(L\(L'\(L\reshape(Qi'*(w.*Qj), [], 1)))), r_s, r_s);
        [w, ~] = pcg(@(w) beta*w + sum((Qi*Gt(w)).*Qj, 2), rhs, 1e-10, 2000);
        [U, s, V] = svd(Gt(w)); s = diag(s); r = max(1, nnz(s > 1e-14*max(s(1), realmin)));
        [A, B] = bb_round_lr([Ra, Qr*(U(:, 1:r).*s(1:r)')], [Rb, Qr*V(:, 1:r)], tol);
    else
        A = Ra; B = Rb;
    end
    hist.rank_p(end+1) = size(A, 2); hist.nI(end+1) = numel(li); hist.read(end+1) = Rr.reads/n^2;
    hist.pcg(end+1) = i1.its + i2.its; hist.time(end+1) = toc(t0);
end
end

function v = getopt(s, f, d)
if isfield(s, f) && ~isempty(s.(f)), v = s.(f); else, v = d; end
end
