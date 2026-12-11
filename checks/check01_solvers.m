%CHECK01_SOLVERS  Quick correctness checks of the solvers (about one minute).
%    1. fast K^{-1} (sine transforms) == sparse solve
%    2. K^{-1} on factors (exponential sum) == exact K^{-1}
%    3. full-grid PDAS: the output satisfies the discrete optimality system
%       K(y) = u, K(p) = y - y_d, u = bb_control_law(p)   (gamma = 0 and gamma > 0)
%    4. the full-grid optimum beats random feasible perturbations (convexity)
%    5. low-rank PDAS == full-grid PDAS on a small grid
%    6. run-encoded pattern (bb_pattern_runs) == pattern read on the full grid
%    7. grid-free low-rank PDAS (no n x n object) == full-grid PDAS
%    8-11. heat equation: propagator vs expm, optimality system, propagator on factors,
%       low-rank space-time PDAS vs full-grid PDAS
%   12-13. elliptic problem in 3D: fast K^{-1}, tensor-train PDAS vs full-grid PDAS
%       (all frequencies: exact; fewer frequencies: approximation)
%   14. heat equation in 3D: tensor-train PDAS vs full-grid PDAS
%   15. convection-diffusion: adjoint test, low-rank vs full-grid PDAS
%   16. non-separable coefficient: K_a on factors, low-rank PDAS vs sparse-Cholesky PDAS
%   17. 3D heating application: Robin basis, heater mask, target given by a source
%   Every line prints the error and the tolerance test; the last line says whether all
%   checks passed.

clear; addpath(genpath(fullfile(fileparts(mfilename('fullpath')), '..', 'src')));
rng(0);
fprintf('\nCHECK01  correctness checks of the solvers\n');
n = 63; beta = 1e-6;
S = bb_lr_setup(bb_laplace_fd(n));
[ydA, ydB] = bb_target_lowrank(S.x); yd = ydA*ydB';
ok = true;

% 1
F = randn(n);
e1 = norm(S.kinv(F) - reshape(S.K\F(:), n, n), 'fro')/norm(S.kinv(F), 'fro');
ok = bb_check_report('1. fast K^{-1} vs sparse solve', e1, 1e-12) && ok;

% 2
A = randn(n, 3); B = randn(n, 3);
[KA, KB] = bb_kinv_lr(S, A, B, 1e-12);
X = S.kinv(A*B');
e2 = norm(KA*KB' - X, 'fro')/norm(X, 'fro');
ok = bb_check_report(sprintf('2. K^{-1} on factors (rank %d -> %d)', 3, size(KA,2)), e2, 1e-8) && ok;

% 3
for gamma = [0, 1e-3]
    r = bb_pdas_full(S, yd, beta, gamma);
    ey = norm(reshape(S.K*r.y(:), n, n) - r.u, 'fro')/norm(r.u, 'fro');
    ep = norm(reshape(S.K*r.p(:), n, n) - (r.y - yd), 'fro')/norm(r.y - yd, 'fro');
    eu = max(abs(r.u(:) - reshape(bb_control_law(r.p, beta, gamma), [], 1)));
    ok = bb_check_report(sprintf('3. optimality system, gamma = %g (%d its, u=0 on %.0f%%)', ...
        gamma, r.its, 100*mean(r.u(:) == 0)), max([ey, ep, eu]), 1e-10) && ok;
end

% 4
r = bb_pdas_full(S, yd, beta, 0);
Jfun = @(u) 0.5*sum(sum((S.kinv(u) - yd).^2)) + beta/2*sum(u(:).^2);
worse = true;
for k = 1:20
    v = min(max(r.u + 0.05*randn(n), -1), 1);
    worse = worse && (Jfun(v) >= r.J*(1 - 1e-12));
end
ok = bb_check_report('4. optimum beats 20 random feasible perturbations', double(~worse), 0.5) && ok;

% 5
[A, B] = bb_pdas_lowrank(S, ydA, ydB, beta, 0, struct());
e5 = norm(A*B' - r.p, 'fro')/norm(r.p, 'fro');
ok = bb_check_report(sprintf('5. low-rank PDAS vs full PDAS (rank of p %d)', size(A,2)), e5, 1e-5) && ok;

% 6
for gamma = [0, 1e-3]
    rg = bb_pdas_full(S, yd, beta, gamma);
    [Uq, sq, Vq] = svd(rg.p); A = Uq(:, 1:20)*sq(1:20, 1:20); B = Vq(:, 1:20);
    [c, I, ~, sh] = bb_active_sets(A*B', beta, gamma, -1, 1);
    R = bb_pattern_runs(A, B, beta, gamma, -1, 1);
    W = randn(n, 5);
    e6 = max([norm(bb_runs_apply(R, W) - c*W, 'fro'), norm(bb_runs_apply(R, W, true) - c'*W, 'fro')])/norm(c*W, 'fro') ...
         + double(~isequal(R.Ilin(:), find(I))) + norm(R.shI - sh(I));
    ok = bb_check_report(sprintf('6. run-encoded pattern == full pattern, gamma = %g', gamma), e6, 1e-12) && ok;
end

% 7
S0 = bb_lr_setup(bb_laplace_fd(n, false));      % no n x n object at all
for gamma = [0, 1e-3]
    rg = bb_pdas_full(S, yd, beta, gamma);
    [A, B, h] = bb_pdas_lowrank(S0, ydA, ydB, beta, gamma, struct());
    e8 = norm(A*B' - rg.p, 'fro')/norm(rg.p, 'fro');
    ok = bb_check_report(sprintf('7. grid-free low-rank PDAS vs full PDAS, gamma = %g (%d its)', gamma, numel(h.read)), e8, 1e-5) && ok;
end

% 8-11: space-time (heat equation, midpoint exponential scheme, bb_heat_setup)
nh = 15; nth = 8; H = bb_heat_setup(nh, nth, 0.1); Sh = bb_laplace_fd(nh);
E = expm(-H.tau*full(Sh.K)); Es = expm(-H.tau/2*full(Sh.K)); U = randn(nh, nh, nth); Rr = randn(nh, nh, nth);
Y = H.phi(U); y = zeros(nh^2, 1); e9 = 0;
for k = 1:nth
    y = E*y + H.tau*(Es*reshape(U(:,:,k), [], 1)); e9 = max(e9, norm(y - reshape(Y(:,:,k), [], 1))/norm(y));
end
e9 = e9 + abs(sum(Y(:).*Rr(:)) - sum(U(:).*reshape(H.phit(Rr), [], 1)))/norm(Y(:))/norm(Rr(:));
ok = bb_check_report('8. heat propagator vs expm time stepping, adjoint test', e9, 1e-12) && ok;

nh = 31; nth = 16; H = bb_heat_setup(nh, nth, 0.1);
[hA, hB, Yd] = bb_heat_target(H.x, H.t, H.T);
% continuation in beta (from zero, PDAS may cycle on this coarse grid at beta = 1e-6)
pc = []; for bc = [1e-3 1e-4 1e-5], rc = bb_heat_pdas_full(H, Yd, bc, 0, struct('p0', pc)); pc = rc.p; end
r0 = bb_heat_pdas_full(H, Yd, beta, 0, struct('p0', pc)); gh = [0, 0.3*max(abs(r0.p(:)))];
for gamma = gh
    r = bb_heat_pdas_full(H, Yd, beta, gamma, struct('p0', pc));
    ep = norm(reshape(r.p - H.phit(H.phi(r.u) - Yd), [], 1))/norm(r.p(:));
    eu = max(abs(r.u(:) - reshape(bb_control_law(r.p, beta, gamma), [], 1)));
    ok = bb_check_report(sprintf('9. heat optimality system, gamma = %.1e (%d its, u=0 on %.0f%%)', ...
        gamma, r.its, 100*mean(r.u(:) == 0)), max(ep, eu), 1e-10) && ok;
end

A = cell(nth, 1); B = cell(nth, 1); X = zeros(nh, nh, nth);
for k = 1:nth, A{k} = randn(nh, 2); B{k} = randn(nh, 2); X(:,:,k) = A{k}*B{k}'; end
sA = @(C) cellfun(@bb_dst1, C, 'UniformOutput', false); e11 = 0;
for dir = {'fwd', 'adj'}
    [YA, YB] = bb_heat_prop_lr(H, sA(A), sA(B), dir{1}, 1e-13); YA = sA(YA); YB = sA(YB);
    if strcmp(dir{1}, 'fwd'), Z = H.phi(X); else, Z = H.phit(X); end
    for k = 1:nth, e11 = max(e11, norm(YA{k}*YB{k}' - Z(:,:,k), 'fro')/norm(Z(:))); end
end
ok = bb_check_report('10. heat propagator on factors (fwd and adjoint) vs full', e11, 1e-10) && ok;

for gamma = gh
    r = bb_heat_pdas_full(H, Yd, beta, gamma, struct('p0', pc));
    o12 = struct(); o12.p0 = {};          % continuation in beta, as for check 9
    for bc = [1e-3 1e-4 1e-5 beta]
        [PA, PB, h] = bb_heat_pdas_lowrank(H, hA, hB, bc, gamma, o12); o12.p0 = {PA, PB};
    end
    P = zeros(nh, nh, nth); for k = 1:nth, P(:,:,k) = PA{k}*PB{k}'; end
    e12 = norm(P(:) - r.p(:))/norm(r.p(:));
    ok = bb_check_report(sprintf('11. low-rank space-time PDAS vs full, gamma = %.1e (%d its)', gamma, numel(h.read)), e12, 1e-5) && ok;
end

% 12-13: 3D Poisson in TT (bb_poisson3_setup, bb_pdas3_lowrank)
n3 = 15; S3 = bb_poisson3_setup(n3); T1 = spdiags(ones(n3,1)*[-1 2 -1], -1:1, n3, n3)/S3.h^2; I1 = speye(n3);
K3 = kron(kron(I1, I1), T1) + kron(kron(I1, T1), I1) + kron(kron(T1, I1), I1);
F3 = randn(n3, n3, n3); X3 = S3.kinv(F3);
e13 = norm(K3*X3(:) - F3(:))/norm(F3(:));
ok = bb_check_report('12. 3D fast K^{-1} vs sparse 7-point Laplacian', e13, 1e-12) && ok;
full3 = @(T, n) reshape(T.C1*reshape(reshape(T.C2, [], size(T.C2, 3))*T.C3, size(T.C2, 1), []), n, n, n);
n3 = 31; S3 = bb_poisson3_setup(n3); S30 = bb_poisson3_setup(n3, false); [F3, Yd3] = bb_target3(S3.x);
r3 = bb_pdas_full(S3, Yd3, beta);
for gamma = [0, 0.3*max(abs(r3.p(:)))]
    rg = bb_pdas_full(S3, Yd3, beta, gamma);
    T3 = bb_pdas3_lowrank(S30, F3, beta, gamma, struct('r_f', n3, 'r_s', n3));
    e14 = norm(reshape(full3(T3, n3) - rg.p, [], 1))/norm(rg.p(:));
    ok = bb_check_report(sprintf('13. 3D TT PDAS, all frequencies, vs full, gamma = %.1e', gamma), e14, 1e-8) && ok;
end
T3 = bb_pdas3_lowrank(S30, F3, beta, 0, struct('r_f', 24, 'r_s', 16));
e14 = norm(reshape(full3(T3, n3) - r3.p, [], 1))/norm(r3.p(:));
ok = bb_check_report('13. 3D TT PDAS, r_f = 24, r_s = 16, vs full', e14, 1e-5) && ok;

% 14: 3D + time (bb_heat3_setup, bb_heat3_pdas_lowrank)
n4 = 15; nt4 = 8; H4 = bb_heat3_setup(n4, nt4, 0.1, true); [F4, Yd4] = bb_heat3_target(H4.x, H4.t, 0.1);
for b4 = [beta, 1e-3]
    pc = []; for bc = [1e-3 1e-4 1e-5], if bc > b4, rc = bb_heat_pdas_full(H4, Yd4, bc, 0, struct('p0', pc)); pc = rc.p; end, end
    r4 = bb_heat_pdas_full(H4, Yd4, b4, 0, struct('p0', pc));      % reference (continuation in beta)
    for rr = [n4 n4; 8 6]'
        o4 = struct('r_f', rr(1), 'r_s', rr(2)); o4.p0 = {};
        for bc = [1e-3 1e-4 1e-5 b4], if bc >= b4, T4 = bb_heat3_pdas_lowrank(H4, F4, bc, 0, o4); o4.p0 = T4; end, end
        P4 = zeros(size(r4.p)); for k = 1:nt4, P4(:,:,:,k) = bb_tt3_full(T4{k}); end
        e15 = norm(P4(:) - r4.p(:))/norm(r4.p(:));
        % with r_f < n the error is the low-frequency truncation (bound ~ 1/(16 (r_f+1)^4))
        ok = bb_check_report(sprintf('14. 3D + time PDAS vs full, beta = %.0e, r_f = %d, r_s = %d', b4, rr), e15, 1e-5 + 1e-4*(rr(1) < n4)) && ok;
    end
end

% 15: convection-diffusion (exact separable propagator with dense 1D factors)
H5 = bb_heat_setup(31, 16, 0.1, struct('type', 'dirichlet', 'b', [40 40]));
[a5, b5, Yd5] = bb_heat_target(H5.x, H5.t, 0.1);
U5 = randn(31, 31, 16); R5 = randn(31, 31, 16);
e16 = abs(sum(reshape(H5.phi(U5).*R5, [], 1)) - sum(reshape(U5.*H5.phit(R5), [], 1)))/norm(U5(:))/norm(R5(:));
ok = bb_check_report('15. convection: adjoint test of the space-time operator', e16, 1e-12) && ok;
r5 = bb_heat_pdas_full(H5, Yd5, beta);
[P5a, P5b] = bb_heat_pdas_lowrank(H5, a5, b5, beta, 0, struct('r_s', 31));
P5 = bb_slices_full(P5a, P5b);
ok = bb_check_report('15. convection: low-rank space-time PDAS vs full', norm(P5(:) - r5.p(:))/norm(r5.p(:)), 1e-5) && ok;

% 16: non-separable coefficient (low-rank PCG, Galerkin strip)
S6 = bb_varcoef_setup(31, 4, 'inclusions', true); [a6, b6] = bb_target_lowrank(S6.x);
[U6, V6] = bb_ka_apply(S6, a6, b6);
ok = bb_check_report('16. variable coefficient: K_a on factors vs sparse', norm(U6*V6' - S6.Kfull(a6*b6'), 'fro')/norm(S6.Kfull(a6*b6'), 'fro'), 1e-12) && ok;
r6 = bb_pdas_full(S6, a6*b6', beta);
[A6, B6] = bb_pdas_lowrank_ka(S6, a6, b6, beta, 0, struct('r_s', 20));
ok = bb_check_report('16. variable coefficient: low-rank PDAS vs sparse PDAS', norm(A6*B6' - r6.p, 'fro')/norm(r6.p, 'fro'), 1e-4) && ok;

% 17: 3D + time application: Robin basis, heater mask, target given by a source
[H7, F7, m7, P7] = bb_app_heating3(15, 6, struct('layer', 0.3), true);
S7 = zeros(15, 15, 15, 6); for k = 1:6, S7(:,:,:,k) = F7{k}{1}.*F7{k}{2}'.*reshape(F7{k}{3}, 1, 1, 15); end
M7 = m7{1}.*m7{2}'.*reshape(m7{3}, 1, 1, 15); b7 = 1e-3;
r7 = bb_heat_pdas_full(H7, H7.phi(S7), b7, 0, struct('ua', 0, 'ub', P7.ub, 'mask', M7));
T7 = bb_heat3_pdas_lowrank(H7, F7, b7, 0, struct('ua', 0, 'ub', P7.ub, 'mask', {m7}, 'source', true, 'r_f', 15, 'r_s', 15));
Q7 = zeros(size(r7.p)); for k = 1:6, Q7(:,:,:,k) = bb_tt3_full(T7{k}); end
ok = bb_check_report('17. 3D + time, Robin + heater mask + source target, vs full', norm(Q7(:) - r7.p(:))/norm(r7.p(:)), 1e-6) && ok;

if ok, fprintf('\nAll checks passed.\n'); else, fprintf('\nSOME CHECKS FAILED.\n'); end
