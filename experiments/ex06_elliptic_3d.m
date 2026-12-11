%EX06_ELLIPTIC_3D  Table "3D problems", top (tab:3d), and Figure "Elliptic problem in three
%   dimensions" (fig:fields3d), Section 7, "Large-scale problems".
%
%   -Delta y = u in (0,1)^3, y = 0 on the boundary, -1 <= u <= 1, beta = 1e-6, with the
%   CP-rank-2 target of bb_target3. Low-rank solver bb_pdas3_lowrank (tensor train
%   x | y | z, nothing of size n^3 is formed) against the full-grid PDAS (bb_pdas_full with
%   bb_poisson3_setup) where n^3 <= ref_max.
%   Columns: iterations (low-rank / full), TT ranks of p at relative accuracy 1e-6,
%   relative error of p and of the cost, nodes where the controls differ by more than 1e-3,
%   fraction of p read, storage of the tensor train relative to n^3, time (low-rank / full)
%   and the time spent in steps (i)-(ii) and (iii).
%   Figure (n = n_fig): level sets of the target, the switching surface {p = 0} for
%   gamma = 0, and the regions u = ub, u = ua for gamma = 0.3 max|p_box|, from the TT
%   factors of p evaluated on every second node.
%   Runtime: about 5 minutes up to n = 1023; n = 2047 takes about 20 minutes (remove it
%   from ns to skip it).

clear; addpath(genpath(fullfile(fileparts(mfilename('fullpath')), '..', 'src')));
% ---------------------------------------------------------------- parameters
ns = [127 255 511 1023 2047];
r_f = 48;                % x- and z-frequencies of the control kept in step (ii)
r_s = 20;                % frequencies per direction in step (iii)
beta = 1e-6;
ref_max = 2e7;           % full-grid reference only if n^3 <= ref_max
do_plots = true;
n_fig = 255;             % grid of the figure
gamma_frac_fig = 0.3;    % sparse problem of the figure: gamma = gamma_frac_fig * max|p_box|
% ---------------------------------------------------------------------------

fprintf('\nEX06  3D elliptic problem, low-rank vs full (beta = %.0e, r_f = %d, r_s = %d)\n', beta, r_f, r_s);
fprintf('     n  | its LR/full | TT ranks p | err p   | dJ/J     | diff u   | read  | storage | time LR (full)       [steps (i)-(ii), (iii)]\n');
Tab = zeros(0, 15); opts = struct('r_f', r_f, 'r_s', r_s);
for n = ns
    S0 = bb_poisson3_setup(n, false); F = bb_target3(S0.x);
    has_ref = n^3 <= ref_max; tr = NaN; its_ref = NaN; ep = NaN; dJ = NaN; nd = NaN;
    if has_ref
        S = bb_poisson3_setup(n); [~, Yd] = bb_target3(S.x);
        tic; ref = bb_pdas_full(S, Yd, beta); tr = toc; its_ref = ref.its;
    end
    tic; [T, hist] = bb_pdas3_lowrank(S0, F, beta, 0, opts); tl = toc;
    stor = (numel(T.C1) + numel(T.C2) + numel(T.C3))/n^3;
    if has_ref
        P = bb_tt3_full(T); u = bb_control_law(P, beta); y = S.kinv(u);
        J = 0.5*sum((y(:) - Yd(:)).^2) + beta/2*sum(u(:).^2);
        nd = nnz(abs(u - ref.u) > 1e-3); ep = norm(P(:) - ref.p(:))/norm(ref.p(:)); dJ = (J - ref.J)/ref.J;
        clear P u y S Yd ref
    end
    tb = sum(hist.time, 1);
    fprintf('  %5d |   %2d / %3s  |  (%2d,%2d)   | %7.1e | %+8.1e | %8s | %4.1f%% | %.1e | %7.1f s (%6.1f s) [%.1f s, %.1f s]\n', ...
        n, numel(hist.read), num2str(its_ref), T.r6, ep, dJ, num2str(nd), 100*max(hist.read), stor, tl, tr, tb);
    Tab(end+1, :) = [n, numel(hist.read), its_ref, T.r6, ep, dJ, nd, max(hist.read), stor, tl, tr, tb, max(hist.pcg)]; %#ok<SAGROW>
end
save(bb_results_file('ex06_elliptic_3d'), 'ns', 'r_f', 'r_s', 'beta', 'Tab');

if do_plots
    n = n_fig; S0 = bb_poisson3_setup(n, false); [F, Yd] = bb_target3(S0.x);
    Tb = bb_pdas3_lowrank(S0, F, beta, 0, opts);                       % box constraints
    [A0, B0] = bb_tt3_slices(Tb);
    gamma = gamma_frac_fig*max(cellfun(@(b) max(max(abs(A0*b'))), B0));
    Tg = bb_pdas3_lowrank(S0, F, beta, gamma, opts);                   % sparse
    id = 1:2:n; xs = S0.x(id);                                         % every second node
    sub = @(T) struct('C1', T.C1(id, :), 'C2', T.C2(:, id, :), 'C3', T.C3(:, id));
    Pb = bb_tt3_full(sub(Tb)); Pg = bb_tt3_full(sub(Tg)); Ys = Yd(id, id, id); clear Yd
    [X, Y, Z] = meshgrid(xs, xs, xs);                                  % meshgrid order: (y, x, z)
    pm = @(V) permute(V, [2 1 3]);
    figure('Name', 'ex06: 3D elliptic problem (figure fig:fields3d)');
    subplot(1, 3, 1); m = max(abs(Ys(:)));
    patch(isosurface(X, Y, Z, pm(Ys), m/2), 'FaceColor', 'r', 'EdgeColor', 'none'); hold on;
    patch(isosurface(X, Y, Z, pm(Ys), -m/2), 'FaceColor', 'b', 'EdgeColor', 'none');
    title('target y_d = \pm max|y_d|/2');
    subplot(1, 3, 2);
    patch(isosurface(X, Y, Z, pm(Pb), 0), 'FaceColor', [.8 .5 .2], 'EdgeColor', 'none');
    title('\gamma = 0: switching surface p = 0');
    subplot(1, 3, 3);
    patch(isosurface(X, Y, Z, pm(Pg), -gamma - beta), 'FaceColor', 'r', 'EdgeColor', 'none'); hold on;
    patch(isosurface(X, Y, Z, pm(Pg), gamma + beta), 'FaceColor', 'b', 'EdgeColor', 'none');
    title('\gamma > 0: u = u_b (red), u = u_a (blue)');
    for j = 1:3
        subplot(1, 3, j); axis([0 1 0 1 0 1]); axis equal; view(3); camlight; lighting gouraud;
        xlabel('x_1'); ylabel('x_2'); zlabel('x_3'); box on;
    end
end
