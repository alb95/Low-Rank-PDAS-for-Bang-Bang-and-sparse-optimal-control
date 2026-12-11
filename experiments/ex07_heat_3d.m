%EX07_HEAT_3D  Table "3D problems", bottom (tab:3d), Section 7, "Large-scale problems".
%
%   y_t - Delta y = u in (0,1)^3 x (0,T), T = 0.1, y = 0 on the boundary, y(0) = 0,
%   -1 <= u <= 1, beta = 1e-6, moving target of CP rank 2 per time slice (bb_heat3_target).
%   Low-rank solver bb_heat3_pdas_lowrank (adjoint stored by time slices, each a tensor
%   train x | y | z) against the full-grid PDAS (bb_heat_pdas_full) where n^3*nt <= ref_max.
%   From zero, PDAS (low-rank and full) does not converge on the coarsest grid at
%   beta = 1e-6: there we use continuation in beta (beta_cont, then beta), and on every
%   finer grid nested iteration: the solution of the previous grid, interpolated
%   (bb_tt3_interp), is the initial guess, and only beta is solved. The full-grid solver
%   uses the same initial guesses. The times include the continuation on the first grid.
%   Columns: iterations (low-rank / full), largest TT ranks of the slices of p, size of the
%   inactive set, fraction of p read, relative error of p and of the cost, storage relative
%   to n^3*nt, time (low-rank / full) and the time spent in steps (i)-(ii) and (iii).
%   Runtime: about 35 minutes (the last two grids take about 10 and 20 minutes).

clear; addpath(genpath(fullfile(fileparts(mfilename('fullpath')), '..', 'src')));
% ---------------------------------------------------------------- parameters
cases = [31 16; 63 32; 127 64; 191 64];   % [n nt], increasing (nested iteration)
T = 0.1;
beta = 1e-6;
beta_cont = [1e-3 1e-4 1e-5];   % continuation in beta on the first grid
r_f = 32;                % x- and z-frequencies of the control kept in step (ii)
r_s = 12;                % frequencies per direction in step (iii)
ref_max = 1e7;           % full-grid reference only if n^3*nt <= ref_max
maxit = 60;
% ---------------------------------------------------------------------------

fprintf('\nEX07  heat equation in 3D, low-rank vs full (T = %g, beta = %.0e, r_f = %d, r_s = %d)\n', T, beta, r_f, r_s);
fprintf('     n   nt | its LR/full | TT ranks <= | |I|      | read  | err p   | dJ/J     | storage | time LR (full)       [steps (i)-(ii), (iii)]\n');
Tab = zeros(0, 15); lopts = struct('r_f', r_f, 'r_s', r_s, 'maxit', maxit);
for c = 1:size(cases, 1)
    n = cases(c, 1); nt = cases(c, 2); has_ref = n^3*nt <= ref_max;
    H = bb_heat3_setup(n, nt, T, has_ref);
    tr = NaN; its_ref = NaN; ep = NaN; dJ = NaN;
    if has_ref                                       % full-grid reference
        [F, Yd] = bb_heat3_target(H.x, H.t, T);
        p0 = []; tic;
        if c == 1
            for bc = beta_cont
                rc = bb_heat_pdas_full(H, Yd, bc, 0, struct('p0', p0, 'maxit', maxit)); p0 = rc.p;
            end
        else
            p0 = zeros(n, n, n, nt); q0 = bb_tt3_interp(Hprev, TP, H);
            for k = 1:nt, p0(:,:,:,k) = bb_tt3_full(q0{k}); end
        end
        ref = bb_heat_pdas_full(H, Yd, beta, 0, struct('p0', p0, 'maxit', maxit)); tr = toc;
        its_ref = ref.its; clear p0
    else
        F = bb_heat3_target(H.x, H.t, T);
    end
    tic;                                             % low-rank solver
    if c == 1
        q0 = {};
        for bc = beta_cont
            lopts.p0 = q0; q0 = bb_heat3_pdas_lowrank(H, F, bc, 0, lopts);
        end
    else
        q0 = bb_tt3_interp(Hprev, TP, H);
    end
    lopts.p0 = q0; [TP, hist] = bb_heat3_pdas_lowrank(H, F, beta, 0, lopts); tl = toc;
    Hprev = H;
    stor = sum(cellfun(@(T3) numel(T3.C1) + numel(T3.C2) + numel(T3.C3), TP))/(n^3*nt);
    if has_ref
        P = zeros(n, n, n, nt); for k = 1:nt, P(:,:,:,k) = bb_tt3_full(TP{k}); end
        u = bb_control_law(P, beta); y = H.phi(u);
        J = 0.5*sum((y(:) - Yd(:)).^2) + beta/2*sum(u(:).^2);
        ep = norm(P(:) - ref.p(:))/norm(ref.p(:)); dJ = (J - ref.J)/ref.J; clear P u y ref Yd
    end
    rk = max(hist.ranks, [], 1); tb = sum(hist.time, 1);
    fprintf('  %4d %4d |   %2d / %3s  |  (%2d,%2d)    | %8d | %4.1f%% | %7.1e | %+8.1e | %.1e | %7.1f s (%6.1f s) [%.1f s, %.1f s]\n', ...
        n, nt, numel(hist.read), num2str(its_ref), rk, hist.nI(end), 100*max(hist.read), ep, dJ, stor, tl, tr, tb);
    Tab(end+1, :) = [n, nt, numel(hist.read), its_ref, rk, hist.nI(end), max(hist.read), ep, dJ, stor, tl, tr, tb]; %#ok<SAGROW>
end
save(bb_results_file('ex07_heat_3d'), 'cases', 'T', 'beta', 'beta_cont', 'r_f', 'r_s', 'Tab');
