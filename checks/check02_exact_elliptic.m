%CHECK02_EXACT_ELLIPTIC  Convergence to a known exact solution of the continuous problem,
%   elliptic case, in two and three dimensions (not in the paper).
%
%   Manufactured solution. With an extra source f in the state equation,
%       min 1/2 |y - y_d|^2 + beta/2 |u|^2 + gamma |u|_1,   K y = u + f,   ua <= u <= ub,
%   we choose the adjoint pbar and the state ybar in closed form and set
%   ubar = bb_control_law(pbar) (bang-bang or bang-off-bang, with curved switching lines
%   that are not aligned with the grid), f = K ybar - ubar and y_d = ybar - K pbar, so that
%   (ybar, ubar, pbar) satisfies the continuous optimality system exactly. The solvers have
%   no source term: since p = K^{-2}(u) - K^{-1}(y_d - K^{-1} f), they are given the
%   equivalent target y_d - K^{-1}(f_h), computed on the grid and, for the low-rank solvers,
%   compressed to factors (SVD in 2D, Tucker -> CP in 3D, relative tolerance tol_target).
%   The errors are measured at the nodes: max |p_h - pbar|, max |y_h - ybar| and the L1
%   error of u (sum |u_h - ubar| times the cell volume), for the full-grid and the
%   low-rank solvers.
%   Exact solutions (A = 1, s2(s) = sin(2 pi s), q(s) = sin(pi s)^2):
%       2D: pbar = A (s2(x) s2(y)/2 - q(x) q(y)),   ybar = sin(pi x) sin(2 pi y),
%       3D: pbar = A (s2 s2 s2 - q q q),             ybar = sin(pi x) sin(2 pi y) sin(pi z).
%   Expected: second order in h for p and y; the L1 error of u is O(h^2) as well (the
%   switching lines are crossed transversally). The low-rank solvers must give the same
%   errors as the full-grid ones.
%   Runtime: about 1 minute.

clear; addpath(genpath(fullfile(fileparts(mfilename('fullpath')), '..', 'src')));
% ---------------------------------------------------------------- parameters
ns_2d = [15 31 63 127 255 511];
ns_3d = [7 15 31 63 127];
beta = 1e-3; A = 1;               % size of pbar; the inactive strips have width ~ beta/A
gammas = [0 0.1];                 % bang-bang and bang-off-bang (|pbar| < gamma: u = 0)
ua = -1; ub = 1;
tol_target = 1e-11;               % relative tolerance of the compressed target
r_s = 20;                         % low-rank options; r_f = min(48, n)
do_lowrank = true;                % also run the low-rank solvers
do_plots = true;
% ---------------------------------------------------------------------------
fprintf('\nCHECK02  exact solutions, elliptic problem: beta = %.0e, A = %g, gamma = [%s]\n', beta, A, num2str(gammas));
phi = @(p, g) bb_control_law(p, beta, g, ua, ub);
s2 = @(s) sin(2*pi*s); q = @(s) sin(pi*s).^2; c2 = @(s) cos(2*pi*s);
res = struct();

% =============================== 2D ===============================
fprintf('\n--- 2D Poisson ---\n');
for gamma = gammas
    E = zeros(numel(ns_2d), 7);
    for in = 1:numel(ns_2d)
        n = ns_2d(in); S = bb_laplace_fd(n); x = S.x; h = S.h;
        X = x; Y = x';
        pb = A*(s2(X).*s2(Y)/2 - q(X).*q(Y));
        lapp = A*(-4*pi^2*s2(X).*s2(Y) - 2*pi^2*(c2(X).*q(Y) + q(X).*c2(Y)));
        yb = sin(pi*X).*sin(2*pi*Y);
        ubar = phi(pb, gamma);
        f = 5*pi^2*yb - ubar; yd = yb + lapp;
        ydt = yd - S.kinv(f);
        r = full_solve(@(b, o) bb_pdas_full(S, ydt, b, gamma, o), beta);
        yh = S.kinv(r.u + f);
        E(in, 1:4) = [h, max(abs(r.p(:) - pb(:))), max(abs(yh(:) - yb(:))), h^2*sum(abs(r.u(:) - ubar(:)))];
        if do_lowrank
            [ydA, ydB] = lr_factors(ydt, tol_target);
            S0 = bb_lr_setup(bb_laplace_fd(n, false));
            [PA, PB] = bb_pdas_lowrank(S0, ydA, ydB, beta, gamma, struct('r_s', r_s, 'ua', ua, 'ub', ub));
            pl = PA*PB'; ul = phi(pl, gamma); yl = S.kinv(ul + f);
            E(in, 5:7) = [max(abs(pl(:) - pb(:))), max(abs(yl(:) - yb(:))), h^2*sum(abs(ul(:) - ubar(:)))];
        else
            E(in, 5:7) = NaN;
        end
    end
    print_table(sprintf('2D, gamma = %g', gamma), ns_2d, E, r.its);
    res.(fname('d2', gamma)) = struct('n', ns_2d, 'E', E);
end

% =============================== 3D ===============================
fprintf('\n--- 3D Poisson ---\n');
for gamma = gammas
    E = zeros(numel(ns_3d), 7);
    for in = 1:numel(ns_3d)
        n = ns_3d(in); S = bb_poisson3_setup(n); x = S.x; h = S.h;
        X = x; Y = x'; Z = reshape(x, 1, 1, n);
        pb = A*(s2(X).*s2(Y).*s2(Z) - q(X).*q(Y).*q(Z));
        lapp = A*(-12*pi^2*s2(X).*s2(Y).*s2(Z) - 2*pi^2*(c2(X).*q(Y).*q(Z) + q(X).*c2(Y).*q(Z) + q(X).*q(Y).*c2(Z)));
        yb = sin(pi*X).*sin(2*pi*Y).*sin(pi*Z);
        ubar = phi(pb, gamma);
        f = 6*pi^2*yb - ubar; yd = yb + lapp;
        ydt = yd - S.kinv(f);
        r = full_solve(@(b, o) bb_pdas_full(S, ydt, b, gamma, o), beta);
        yh = S.kinv(r.u + f);
        E(in, 1:4) = [h, max(abs(r.p(:) - pb(:))), max(abs(yh(:) - yb(:))), h^3*sum(abs(r.u(:) - ubar(:)))];
        if do_lowrank
            F = tucker_cp(ydt, tol_target);
            S0 = bb_poisson3_setup(n, false);
            TP = bb_pdas3_lowrank(S0, F, beta, gamma, struct('r_f', min(48, n), 'r_s', min(r_s, n), 'ua', ua, 'ub', ub));
            pl = bb_tt3_full(TP); ul = phi(pl, gamma); yl = S.kinv(ul + f);
            E(in, 5:7) = [max(abs(pl(:) - pb(:))), max(abs(yl(:) - yb(:))), h^3*sum(abs(ul(:) - ubar(:)))];
        else
            E(in, 5:7) = NaN;
        end
    end
    print_table(sprintf('3D, gamma = %g', gamma), ns_3d, E, r.its);
    res.(fname('d3', gamma)) = struct('n', ns_3d, 'E', E);
end

save(bb_results_file('check02_exact_elliptic'), 'res', 'beta', 'A', 'gammas');
if do_plots, plot_rates(res, {'d2', '2D'; 'd3', '3D'}, gammas, 2); end

% =================================================================================
function r = full_solve(solve, beta)
% Full PDAS from the default start; if it does not converge (cycling on coarse grids),
% continuation in beta.
r = solve(beta, struct());
if r.its >= 60
    o = struct();
    for bc = [1e-1 1e-2 beta], r = solve(bc, o); o.p0 = r.p; end
end
end

function [A, B] = lr_factors(X, tol)
[U, S, V] = svd(X, 'econ'); s = diag(S); r = max(1, nnz(s > tol*s(1)));
A = U(:, 1:r).*s(1:r)'; B = V(:, 1:r);
end

function F = tucker_cp(X, tol)
% HOSVD of an n x n x n array truncated at relative tolerance tol per mode, written as a CP
% decomposition with r1*r2 terms: X = sum_{a,b} U1(:,a) o U2(:,b) o (U3 G(a,b,:)).
n = size(X, 1); U = cell(1, 3); M = X;
for d = 1:3
    Xd = reshape(permute(X, [d, setdiff(1:3, d)]), n, []);
    [Ud, Sd] = svd(Xd, 'econ'); s = diag(Sd); r = max(1, nnz(s > tol*s(1)/sqrt(3)));
    U{d} = Ud(:, 1:r);
end
G = reshape(U{1}'*reshape(M, n, []), [], n, n);
G = permute(reshape(U{2}'*reshape(permute(G, [2 1 3]), n, []), [], size(G, 1), n), [2 1 3]);
G = permute(reshape(U{3}'*reshape(permute(G, [3 2 1]), n, []), [], size(G, 2), size(G, 1)), [3 2 1]);
r1 = size(G, 1); r2 = size(G, 2);
F = {zeros(n, r1*r2), zeros(n, r1*r2), zeros(n, r1*r2)}; k = 0;
for a = 1:r1
    for b = 1:r2
        k = k + 1; F{1}(:, k) = U{1}(:, a); F{2}(:, k) = U{2}(:, b);
        F{3}(:, k) = U{3}*reshape(G(a, b, :), [], 1);
    end
end
end

function s = fname(prefix, gamma)
s = sprintf('%s_g%d', prefix, round(100*gamma));
end

function print_table(name, ns, E, its)
fprintf('\n%s (last full PDAS: %d its)\n', name, its);
fprintf('    n        h    | full: max|p-pb|  rate  max|y-yb|  rate  L1|u-ub|  rate | low-rank: max|p-pb|  L1|u-ub|\n');
for i = 1:numel(ns)
    if i == 1, rt = NaN(1, 3); else, rt = log2(E(i-1, 2:4)./E(i, 2:4)); end
    fprintf('%5d  %8.2e  |    %8.2e  %5.2f   %8.2e %5.2f  %8.2e %5.2f |      %8.2e     %8.2e\n', ...
        ns(i), E(i, 1), E(i, 2), rt(1), E(i, 3), rt(2), E(i, 4), rt(3), E(i, 5), E(i, 7));
end
end

function plot_rates(res, cases, gammas, order)
% log-log plot of the errors against h, with a reference slope h^order (dotted)
figure('Name', 'convergence to the exact solution');
for ic = 1:size(cases, 1)
    subplot(1, size(cases, 1), ic); cols = lines(2);
    g0 = res.(fname(cases{ic, 1}, gammas(1))).E; hh = g0(:, 1); ls = {'-', '--'};
    for ig = 1:numel(gammas)
        Eg = res.(fname(cases{ic, 1}, gammas(ig))).E;
        loglog(Eg(:,1), Eg(:,2), ['o' ls{ig}], 'Color', cols(1,:)); hold on;
        loglog(Eg(:,1), Eg(:,4), ['s' ls{ig}], 'Color', cols(2,:));
        loglog(Eg(:,1), Eg(:,5), 'x', 'Color', cols(1,:), 'MarkerSize', 10);
        loglog(Eg(:,1), Eg(:,7), '+', 'Color', cols(2,:), 'MarkerSize', 10);
    end
    loglog(hh, g0(end,2)*(hh/hh(end)).^order, 'k:');
    grid on; xlabel('h'); title(sprintf('%s (dotted: h^%d)', cases{ic, 2}, order));
    if ic == 1, legend('full: max |p - pbar|', 'full: L1 |u - ubar|', 'low-rank: p', 'low-rank: u', 'Location', 'southeast'); end
end
end
