function [XA, XB, info] = bb_lr_pcg(S, FA, FB, tol, maxit, ttol)
%BB_LR_PCG  Solve K_a(X) = F (bb_varcoef_setup) for X in factored form by preconditioned CG
%   with low-rank iterates (truncated CG, as in Kressner-Tobler). Preconditioner: the
%   constant-coefficient inverse K_0^{-1} by a cheap exponential sum (S.Eprec, accuracy
%   1e-4: it only affects the number of iterations), spectrally equivalent: cond <= amax/amin. Every iterate is rounded to relative accuracy ttol; the
%   residual is recomputed from X every 5 iterations to avoid drift. The images K_a(P) have
%   rank ~ rank(P)*(1 + rank of the coefficient) and are rounded by a randomized range
%   finder (bb_round_lr_rand).
%   tol: relative preconditioned residual sqrt(<r, K_0^{-1} r>/<f, K_0^{-1} f>) (an energy-
%   norm measure; the plain residual cannot go below ttol*cond(K) because of the rounding).
%   info: its, relres, max rank.
if nargin < 4 || isempty(tol), tol = 1e-9; end
if nargin < 5 || isempty(maxit), maxit = 200; end
if nargin < 6 || isempty(ttol), ttol = 1e-2*tol; end
ip = @(A1, B1, A2, B2) sum(sum((A1'*A2).*(B1'*B2)));
Sp = S; if isfield(S, 'Eprec'), Sp.E = S.Eprec; end      % cheap exponential sum as preconditioner
nF = sqrt(ip(FA, FB, FA, FB)); n = size(FA, 1);
if nF == 0, XA = zeros(n, 1); XB = zeros(n, 1); info = struct('its', 0, 'relres', 0, 'rank', 1); return; end
XA = zeros(n, 0); XB = zeros(n, 0); RA = FA; RB = FB;
[ZA, ZB] = bb_kinv_lr(Sp, RA, RB, ttol); PA = ZA; PB = ZB; rz = ip(RA, RB, ZA, ZB); rz0 = rz;
rmax = 0; rel = 1;
for it = 1:maxit
    [QA, QB] = bb_ka_apply(S, PA, PB); [QA, QB] = bb_round_lr_rand(QA, QB, ttol, size(PA, 2) + 20);
    alpha = rz/ip(PA, PB, QA, QB);
    [XA, XB] = bb_round_lr([XA, alpha*PA], [XB, PB], ttol);
    if mod(it, 5) == 0
        [KA, KB] = bb_ka_apply(S, XA, XB); [RA, RB] = bb_round_lr_rand([FA, -KA], [FB, KB], ttol, size(XA, 2) + 20);
    else
        [RA, RB] = bb_round_lr([RA, -alpha*QA], [RB, QB], ttol);
    end
    rmax = max(rmax, size(XA, 2));
    [ZA, ZB] = bb_kinv_lr(Sp, RA, RB, ttol); rz2 = ip(RA, RB, ZA, ZB);
    rel = sqrt(max(rz2, 0)/rz0);
    if rel < tol, break; end
    [PA, PB] = bb_round_lr([ZA, (rz2/rz)*PA], [ZB, PB], ttol); rz = rz2;
end
info = struct('its', it, 'relres', rel, 'rank', rmax);
end
