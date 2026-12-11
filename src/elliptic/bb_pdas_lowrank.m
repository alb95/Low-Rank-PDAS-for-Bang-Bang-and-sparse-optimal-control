function [A, B, hist] = bb_pdas_lowrank(S, ydA, ydB, beta, gamma, opts)
%BB_PDAS_LOWRANK  Low-rank PDAS for the elliptic problem in two dimensions (Section 4 of the paper).
%
%   [A, B, hist] = BB_PDAS_LOWRANK(S, ydA, ydB, beta, gamma, opts)
%
%   Problem:  min 1/2 |y - y_d|^2 + beta/2 |u|^2 + gamma |u|_1,   K y = u,   ua <= u <= ub,
%   with K the 5-point Dirichlet Laplacian on an n x n grid. The only unknown is the adjoint,
%   stored in factored form p = A*B'. The control is never stored: it is read pointwise from
%   p by the control law (bb_control_law). No n x n array is ever formed.
%
%   Inputs
%     S         bb_laplace_fd(n, false) followed by bb_lr_setup (exponential sum for K^{-1})
%     ydA, ydB  factors of the target, y_d = ydA*ydB'
%     beta      Tikhonov weight (> 0);  gamma  L1 weight (>= 0, default 0)
%     opts      struct, all fields optional:
%                 ua, ub  control bounds (-1, 1)
%                 r_f     number of sine frequencies per direction kept in step (ii) (48)
%                 r_s     number of sine frequencies per direction in step (iii) (40)
%                 tol     relative accuracy of every rounding of p (1e-8)
%                 maxit   maximum number of PDAS iterations (40)
%                 runs    options of bb_pattern_runs
%
%   One PDAS iteration:
%     (i)   read the active sets from p, as row-wise runs (bb_pattern_runs, certified);
%     (ii)  R = K^{-2}(c) - K^{-1}(y_d), where c is the control frozen on the active sets.
%           c is projected on the first r_f sines in each direction, Q_f'*c*Q_f, computed
%           exactly from the runs; then K^{-2} is diagonal in the sine basis. K^{-1}(y_d)
%           is computed once, by the exponential sum (bb_kinv_lr);
%     (iii) Newton correction on the thin inactive set I: the system
%           (beta*I + G_II) w = rhs with G = K^{-2} projected on r_s x r_s sine
%           frequencies (bb_strip_correction);
%     then p = R + correction, rounded to relative accuracy tol.
%   The iteration stops when the active sets do not change, or when they change in at most
%   max(5, 1% of the runs) entries for two consecutive iterations.
%
%   Output
%     A, B   factors of the final adjoint, p = A*B'
%     hist   struct with one entry per iteration:
%              hist.rank_p  rank of p after rounding
%              hist.nI      size of the inactive set
%              hist.read    fraction of the n^2 entries of p evaluated in step (i)
%            The number of iterations is numel(hist.read).
if nargin < 5 || isempty(gamma), gamma = 0; end
if nargin < 6, opts = struct(); end
n = S.n;
tol = getopt(opts, 'tol', 1e-8); maxit = getopt(opts, 'maxit', 40);
ua = getopt(opts, 'ua', -1); ub = getopt(opts, 'ub', 1);
ropts = getopt(opts, 'runs', struct()); r_s = min(getopt(opts, 'r_s', 40), n);
r_f = min(getopt(opts, 'r_f', 48), n);
Qf = bb_sine_basis(n, r_f);                           % first r_f sines (n x r_f)
Lf2 = (S.lam(1:r_f) + S.lam(1:r_f)').^2;              % eigenvalues of K^2 on these modes

[KA, KB] = bb_kinv_lr(S, ydA, ydB, tol);              % K^{-1}(y_d), computed once
A = -KA; B = KB;                                      % starting guess p = -K^{-1}(y_d) (u = 0)
prev = []; stall = 0;
hist = struct('rank_p', [], 'nI', [], 'read', []);
for it = 1:maxit
    % (i) active sets as runs; li: linear indices of the inactive set, shI: shifts on it
    Rr = bb_pattern_runs(A, B, beta, gamma, ua, ub, ropts);
    key = [Rr.row, Rr.j0, Rr.cat]; li = Rr.Ilin; shI = Rr.shI;
    if ~isempty(prev)                                 % stopping test on the active sets
        if isequal(size(key), size(prev)) && isequal(key, prev), ch = 0;
        else, ch = size(setxor(key, prev, 'rows'), 1); end
        if ch <= max(5, ceil(0.01*size(key, 1))), stall = stall + 1; else, stall = 0; end
        if ch == 0 || stall >= 2, break; end
        if it == maxit, warning('%s: maxit = %d reached without convergence', mfilename, maxit); end
    end
    prev = key;
    % (ii) R = K^{-2}(P c) - K^{-1}(y_d), with P c = Q_f (Q_f' c Q_f) Q_f'
    Cq = (Qf'*bb_runs_apply(Rr, Qf))./Lf2;           % K^{-2}(P c) in sine coordinates
    [U, sq, V] = svd(Cq); sq = diag(sq);
    rq = max(1, nnz(sqrt(flipud(cumsum(flipud(sq.^2)))) > tol*norm(sq)));
    Ra = Qf*(U(:, 1:rq).*sq(1:rq)'); Rb = Qf*V(:, 1:rq);
    [Ra, Rb] = bb_round_lr([Ra, -KA], [Rb, KB], tol);
    % (iii) Newton correction on the inactive set
    if ~isempty(li)
        [ii, jj] = ind2sub([n n], li);
        rhs = shI - sum(Ra(ii, :).*Rb(jj, :), 2);    % shift minus R on I
        [~, Xa, Xb] = bb_strip_correction(S, li, rhs, beta, r_s);
        [A, B] = bb_round_lr([Ra, Xa], [Rb, Xb], tol);
    else
        A = Ra; B = Rb;
    end
    hist.rank_p(end+1) = size(A, 2); hist.nI(end+1) = numel(li); hist.read(end+1) = Rr.reads/n^2;
end
end

function v = getopt(s, f, d)
if isfield(s, f) && ~isempty(s.(f)), v = s.(f); else, v = d; end
end
