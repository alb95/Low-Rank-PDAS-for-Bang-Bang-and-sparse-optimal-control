%CHECK03_EXACT_HEAT  Convergence to a known exact solution of the continuous problem,
%   heat equation, in two and three space dimensions (not in the paper).
%
%   Manufactured solution. With an extra source f in the state equation,
%       min 1/2 |y - y_d|^2 + beta/2 |u|^2 + gamma |u|_1,   y_t - Delta y = u + f,   ua <= u <= ub,
%   we choose the adjoint pbar and the state ybar in closed form and set
%   ubar = bb_control_law(pbar) (bang-bang or bang-off-bang, with curved switching lines
%   that are not aligned with the grid), f = ybar_t - Delta ybar - ubar and y_d = ybar + pbar_t + Delta pbar, so that
%   (ybar, ubar, pbar) satisfies the continuous optimality system exactly. The solvers have
%   no source term: since p = G(u) - Phi'(y_d - Phi(f)), they are given the
%   equivalent target y_d - Phi(f_h), computed on the grid and, for the low-rank solvers,
%   compressed to factors (SVD in 2D, Tucker -> CP in 3D, relative tolerance tol_target).
%   The errors are measured at the nodes: max |p_h - pbar|, max |y_h - ybar| and the L1
%   error of u (sum |u_h - ubar| times the cell volume), for the full-grid and the
%   low-rank solvers.
%   Exact solutions (T = 0.1, theta(t) = 1/2 + t/T, so that the switching lines move):
%       pbar(t) = A (1 - t/T) (pbar_space - theta(t) q...q),   ybar(t) = (t/T) ybar_space,
%   with pbar_space, ybar_space as in check02; pbar = 0 at t = T, ybar = 0 at t = 0.
%   The control u_m acts on (t_{m-1}, t_m): it is compared with ubar, and p_m with pbar,
%   at the midpoint t_{m-1/2}; y_m with ybar at t_m. With nt = n + 1 time steps the
%   expected order is one (O(tau + h^2), the rate for piecewise constant controls).
%   Runtime: about 2 minutes.

clear; addpath(genpath(fullfile(fileparts(mfilename('fullpath')), '..', 'src')));
% ---------------------------------------------------------------- parameters
ns_2dt = [15 31 63 127];          % nt = n + 1
ns_3dt = [7 15 31];               % nt = n + 1
beta = 1e-3; A = 1;
gammas = [0 0.1];
ua = -1; ub = 1; T = 0.1;
tol_target = 1e-11;
r_s = 20;
do_lowrank = true;                % also run the low-rank solvers
do_plots = true;
% ---------------------------------------------------------------------------
fprintf('\nCHECK03  exact solutions, heat equation: beta = %.0e, A = %g, gamma = [%s], T = %g\n', beta, A, num2str(gammas), T);
phi = @(p, g) bb_control_law(p, beta, g, ua, ub);
s2 = @(s) sin(2*pi*s); q = @(s) sin(pi*s).^2; c2 = @(s) cos(2*pi*s);
res = struct();

% ============================ 2D + time ============================
fprintf('\n--- 2D + time (heat), nt = n + 1, T = %g ---\n', T);
for gamma = gammas
    E = zeros(numel(ns_2dt), 7);
    for in = 1:numel(ns_2dt)
        n = ns_2dt(in); nt = n + 1; H = bb_heat_setup(n, nt, T); x = H.x; h = H.h; tau = H.tau;
        X = x; Y = x';
        tm = reshape(H.t - tau/2, 1, 1, nt); te = reshape(H.t, 1, 1, nt);   % midpoints, ends
        ss = s2(X).*s2(Y)/2; qq = q(X).*q(Y); lq = 2*pi^2*(c2(X).*q(Y) + q(X).*c2(Y));
        P2 = @(t) A*(1 - t/T).*(ss - (1/2 + t/T).*qq);
        Pt = @(t) -(A/T)*(ss - (1/2 + t/T).*qq) - A*(1 - t/T)/T.*qq;
        LP = @(t) A*(1 - t/T).*(-8*pi^2*ss - (1/2 + t/T).*lq);
        Y0 = sin(pi*X).*sin(2*pi*Y);
        pb = P2(tm); ubar = phi(pb, gamma);
        f = (1/T + 5*pi^2*tm/T).*Y0 - ubar;                % at the midpoints
        yb = (te/T).*Y0; yd = yb + Pt(te) + LP(te);        % at the ends
        ydt = yd - H.phi(f);
        r = full_solve(@(b, o) bb_heat_pdas_full(H, ydt, b, gamma, o), beta);
        yh = H.phi(r.u + f); w = h^2*tau;
        E(in, 1:4) = [h, max(abs(r.p(:) - pb(:))), max(abs(yh(:) - yb(:))), w*sum(abs(r.u(:) - ubar(:)))];
        if do_lowrank
            ydA = cell(nt, 1); ydB = cell(nt, 1);
            for k = 1:nt, [ydA{k}, ydB{k}] = lr_factors(ydt(:,:,k), tol_target); end
            o = struct('r_s', r_s, 'ua', ua, 'ub', ub);
            [PA, PB, hist] = bb_heat_pdas_lowrank(H, ydA, ydB, beta, gamma, o);
            if numel(hist.read) >= 40                           % cycling: continuation in beta
                o.p0 = {}; for bc = [1e-1 1e-2 beta]
                    [PA, PB] = bb_heat_pdas_lowrank(H, ydA, ydB, bc, gamma, o); o.p0 = {PA, PB}; end
            end
            pl = zeros(n, n, nt); for k = 1:nt, pl(:,:,k) = PA{k}*PB{k}'; end
            ul = phi(pl, gamma); yl = H.phi(ul + f);
            E(in, 5:7) = [max(abs(pl(:) - pb(:))), max(abs(yl(:) - yb(:))), w*sum(abs(ul(:) - ubar(:)))];
        else
            E(in, 5:7) = NaN;
        end
    end
    print_table(sprintf('2D + time, gamma = %g', gamma), ns_2dt, E, r.its);
    res.(fname('d2t', gamma)) = struct('n', ns_2dt, 'E', E);
end

% ============================ 3D + time ============================
fprintf('\n--- 3D + time (heat), nt = n + 1, T = %g ---\n', T);
for gamma = gammas
    E = zeros(numel(ns_3dt), 7);
    for in = 1:numel(ns_3dt)
        n = ns_3dt(in); nt = n + 1; H = bb_heat3_setup(n, nt, T, true); x = H.x; h = H.h; tau = H.tau;
        X = x; Y = x'; Z = reshape(x, 1, 1, n);
        tm = reshape(H.t - tau/2, 1, 1, 1, nt); te = reshape(H.t, 1, 1, 1, nt);
        sss = s2(X).*s2(Y).*s2(Z); qqq = q(X).*q(Y).*q(Z);
        lq = 2*pi^2*(c2(X).*q(Y).*q(Z) + q(X).*c2(Y).*q(Z) + q(X).*q(Y).*c2(Z));
        P3 = @(t) A*(1 - t/T).*(sss - (1/2 + t/T).*qqq);
        Pt = @(t) -(A/T)*(sss - (1/2 + t/T).*qqq) - A*(1 - t/T)/T.*qqq;
        LP = @(t) A*(1 - t/T).*(-12*pi^2*sss - (1/2 + t/T).*lq);
        Y0 = sin(pi*X).*sin(2*pi*Y).*sin(pi*Z);
        pb = P3(tm); ubar = phi(pb, gamma);
        f = (1/T + 6*pi^2*tm/T).*Y0 - ubar;
        yb = (te/T).*Y0; yd = yb + Pt(te) + LP(te);
        ydt = yd - H.phi(f);
        r = full_solve(@(b, o) bb_heat_pdas_full(H, ydt, b, gamma, o), beta);
        yh = H.phi(r.u + f); w = h^3*tau;
        E(in, 1:4) = [h, max(abs(r.p(:) - pb(:))), max(abs(yh(:) - yb(:))), w*sum(abs(r.u(:) - ubar(:)))];
        if do_lowrank
            F = cell(nt, 1); for k = 1:nt, F{k} = tucker_cp(ydt(:,:,:,k), tol_target); end
            H0 = bb_heat3_setup(n, nt, T, false);
            o = struct('r_f', min(48, n), 'r_s', min(12, n), 'ua', ua, 'ub', ub);
            [TP, hist] = bb_heat3_pdas_lowrank(H0, F, beta, gamma, o);
            if numel(hist.read) >= 40
                o.p0 = {}; for bc = [1e-1 1e-2 beta], TP = bb_heat3_pdas_lowrank(H0, F, bc, gamma, o); o.p0 = TP; end
            end
            pl = zeros(n, n, n, nt); for k = 1:nt, pl(:,:,:,k) = bb_tt3_full(TP{k}); end
            ul = phi(pl, gamma); yl = H.phi(ul + f);
            E(in, 5:7) = [max(abs(pl(:) - pb(:))), max(abs(yl(:) - yb(:))), w*sum(abs(ul(:) - ubar(:)))];
        else
            E(in, 5:7) = NaN;
        end
    end
    print_table(sprintf('3D + time, gamma = %g', gamma), ns_3dt, E, r.its);
    res.(fname('d3t', gamma)) = struct('n', ns_3dt, 'E', E);
end

save(bb_results_file('check03_exact_heat'), 'res', 'beta', 'A', 'gammas', 'T');
if do_plots, plot_rates(res, {'d2t', '2D + time'; 'd3t', '3D + time'}, gammas, 1); end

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
