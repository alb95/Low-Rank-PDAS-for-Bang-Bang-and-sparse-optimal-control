%EX10_LIMITS  Section 7, "Where the method stops paying off": a wide inactive set and a
%   non-separable operator.
%
%   Part A. Wide inactive set: the benchmark of ex04 on 1023^2 x 100, sweeping beta. As beta
%     grows the inactive set widens and the control is no longer bang-bang. Columns:
%     fraction of space-time in the inactive set, iterations, total time and time of
%     step (iii), the system on the inactive set.
%   Part B. Convection: y_t - Delta y + w.grad y = u, w = (Pe, Pe) (along the diagonal, the
%     worst case for the alignment with the grid), central differences, with the moving
%     target of bb_heat_target (n = 255, nt = 64, T = 0.1, r_s = 40). Columns: TT ranks of
%     the adjoint (low-rank solver, and the TT ranks of the control of the full-grid
%     solution), inactive set, relative error of p, time (low-rank / full).
%   Part C. A non-separable coefficient: -div(a grad y) = u with a = 1 + kappa*chi, chi a
%     smoothed indicator of a disk and a rotated ellipse (bb_varcoef_setup), solved by
%     bb_pdas_lowrank_ka (low-rank preconditioned CG) against the same PDAS with sparse
%     Cholesky. Columns: iterations, rank of p (stored / reference at 1e-6), relative
%     error of p and of the cost, inactive set, fraction read, inner PCG iterations per
%     PDAS iteration, time (low-rank / sparse Cholesky).
%   Runtime: part A about 5 minutes, part B about 3 minutes, part C about 30 minutes
%   (kappa = 9 at n = 255 alone takes about 17 minutes).

clear; addpath(genpath(fullfile(fileparts(mfilename('fullpath')), '..', 'src')));
% ---------------------------------------------------------------- parameters
do_parts = [true true true];   % parts A, B, C
% part A
nA = 1023; ntA = 100; betasA = [1e-1 1e-2 1e-3 1e-4 1e-5 1e-6];
% part B
nB = 255; ntB = 64; pecl = [0 50 200]; r_sB = 40;
% part C
kappas = [0 4 9];               % contrast 1 + kappa
nsC = [127 255 511];
n_max_hard = 255;               % largest n for kappa >= 9 (the inner PCG stagnates)
% ---------------------------------------------------------------------------

if do_parts(1)
    T = 1; gamma = 1e-2; ua = -2; ub = 1.5;
    fprintf('\nEX10 A  wide inactive set: benchmark of ex04 on %d^2 x %d, sweep over beta\n', nA, ntA);
    fprintf('  beta   | inactive set | its | time    (step iii)\n');
    H = bb_heat_setup(nA, ntA, T); [ydA, ydB] = bb_heat_target_pps(H);
    TabA = zeros(0, 5);
    for beta = betasA
        tic; [PA, PB, hist] = bb_heat_pdas_lowrank(H, ydA, ydB, beta, gamma, struct('ua', ua, 'ub', ub)); t = toc;
        lf = hist.nI(end)/(nA^2*ntA); ti = sum(hist.time(:, 3));
        fprintf('  %.0e |   %7.3f%%   | %3d | %6.1f s (%6.1f s)\n', beta, 100*lf, numel(hist.read), t, ti);
        TabA(end+1, :) = [beta, lf, numel(hist.read), t, ti]; %#ok<SAGROW>
        clear PA PB
    end
    save(bb_results_file('ex10_limits_A'), 'nA', 'ntA', 'betasA', 'TabA');
end

if do_parts(2)
    T = 0.1; beta = 1e-6; n = nB; nt = ntB;
    fprintf('\nEX10 B  convection, n = %d, nt = %d, T = %g, beta = %.0e, r_s = %d\n', n, nt, T, beta, r_sB);
    fprintf('   Pe  | its LR/full | TT ranks p | TT ranks u (full) | inactive set | err p   | time LR (full)\n');
    TabB = zeros(0, 11);
    for Pe = pecl
        H = bb_heat_setup(n, nt, T, struct('type', 'dirichlet', 'b', [Pe Pe]));
        [ydA, ydB, Yd] = bb_heat_target(H.x, H.t, T);
        tic; ref = bb_heat_pdas_full(H, Yd, beta); tr = toc;
        ku = [bb_erank(reshape(ref.u, n, []), 1e-6), bb_erank(reshape(ref.u, n^2, []), 1e-6)];
        lin = mean(ref.u(:) > -1 & ref.u(:) < 1 & ref.u(:) ~= 0);   % inactive set
        tic; [PA, PB, hist] = bb_heat_pdas_lowrank(H, ydA, ydB, beta, 0, struct('r_s', r_sB)); tl = toc;
        rtt = bb_slices_tt_ranks(PA, PB, 1e-6);
        P = bb_slices_full(PA, PB); ep = norm(P(:) - ref.p(:))/norm(ref.p(:));
        fprintf('  %4d |   %2d / %2d   |  (%2d,%2d)   |    (%4d,%4d)    |   %6.2f%%    | %7.1e | %.1f s (%.1f s)\n', ...
            Pe, numel(hist.read), ref.its, rtt, ku, 100*lin, ep, tl, tr);
        TabB(end+1, :) = [Pe, numel(hist.read), ref.its, rtt, ku, lin, ep, tl, tr]; %#ok<SAGROW>
        clear ref P PA PB Yd
    end
    save(bb_results_file('ex10_limits_B'), 'nB', 'ntB', 'pecl', 'r_sB', 'TabB');
end

if do_parts(3)
    beta = 1e-6;
    fprintf('\nEX10 C  non-separable coefficient a = 1 + kappa*chi (beta = %.0e)\n', beta);
    fprintf('  kappa     n | its LR/ref | rank p LR / ref | err p   | dJ/J     | |I|    | read  | PCG its | time LR (sparse Cholesky)\n');
    TabC = zeros(0, 13);
    for kappa = kappas
        for n = nsC
            if kappa >= 9 && n > n_max_hard, continue; end
            S = bb_varcoef_setup(n, kappa, 'inclusions', true); [ydA, ydB] = bb_target_lowrank(S.x);
            yd = ydA*ydB';
            tic; ref = bb_pdas_full(S, yd, beta); tr = toc; kp = bb_erank(ref.p, 1e-6);
            tic; [A, B, h] = bb_pdas_lowrank_ka(S, ydA, ydB, beta, 0); tl = toc;
            u = bb_control_law(A*B', beta); y = S.kinv(u);
            J = 0.5*norm(y - yd, 'fro')^2 + beta/2*norm(u, 'fro')^2;
            ep = norm(A*B' - ref.p, 'fro')/norm(ref.p, 'fro'); dJ = (J - ref.J)/ref.J;
            fprintf('  %4g  %5d |   %2d / %2d  |    %3d / %3d    | %7.1e | %+8.1e | %6d | %4.1f%% |  %5.1f  | %.1f s (%.1f s)\n', ...
                kappa, n, numel(h.read), ref.its, size(A, 2), kp, ep, dJ, h.nI(end), 100*max(h.read), ...
                mean(h.pcg), tl, tr);
            TabC(end+1, :) = [kappa, n, numel(h.read), ref.its, size(A, 2), kp, ep, dJ, h.nI(end), ...
                max(h.read), mean(h.pcg), tl, tr]; %#ok<SAGROW>
            clear S ref u y yd
        end
    end
    save(bb_results_file('ex10_limits_C'), 'kappas', 'nsC', 'beta', 'TabC');
end
