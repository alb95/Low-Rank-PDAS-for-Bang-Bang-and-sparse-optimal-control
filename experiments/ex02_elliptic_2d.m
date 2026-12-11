%EX02_ELLIPTIC_2D  Table "Elliptic model problem" (tab:2d) and the paragraph on truncating
%   the control (Section 7, "Accuracy and the role of the adjoint").
%
%   Part A. Low-rank PDAS (bb_pdas_lowrank) against the full-grid PDAS (bb_pdas_full) on
%   the elliptic model problem of ex01, for gamma = 0 (bang-bang) and gamma > 0 (sparse).
%   Columns:
%     its LR/full   PDAS iterations of the two solvers
%     rank u, p     numerical ranks of the reference control and adjoint at 1e-6
%     rank stored   rank of the adjoint stored by the low-rank solver (tolerance 1e-8)
%     err p         relative error of the low-rank adjoint (Frobenius norm)
%     |dJ|/J        relative difference of the costs
%     diff u        nodes where |u - u_full| > 1e-3, and how many lie in the inactive set
%                   of the reference
%     read          largest fraction of p evaluated in step (i), over the iterations;
%                   final/oracle: fraction read by the certified test at the solution and
%                   by an oracle that reads only the coarse intervals where the pattern
%                   really changes
%     time          best of n_rep runs. The full-grid solver applies K^{-1} with fast sine
%                   transforms or with dense products by the sine matrix; both are timed
%                   and the faster one is reported.
%   For n > ref_max only the low-rank solver is run.
%
%   Part B. The alternative of storing the CONTROL in low-rank form: the full-grid PDAS with
%   the control truncated to rank r after every iteration (bb_pdas_truncated), against the
%   low-rank PDAS: L1 error of the control and largest violation of the bounds.
%
%   Runtime: about 3 minutes (part A) and 10 minutes (part B) on a laptop.

clear; addpath(genpath(fullfile(fileparts(mfilename('fullpath')), '..', 'src')));
% ---------------------------------------------------------------- parameters
ns = [255 511 1023 2047];  % grid sizes
ref_max = 1023;            % full-grid reference up to this n
beta = 1e-6;
gamma_fracs = [0 0.3];     % gamma = gamma_frac * max|p_box| (0: bang-bang)
r_f = 48;                  % sine frequencies kept in step (ii)
n_rep = 3;                 % timing: best of n_rep runs
do_truncation = true;      % part B
n_trunc = 1023;            % grid of part B
ranks_trunc = [10 20 40 80 160 320];
% ---------------------------------------------------------------------------

fprintf('\nEX02  2D elliptic problem: low-rank vs full-grid PDAS (beta = %.0e, r_f = %d)\n', beta, r_f);
A_tab = zeros(0, 15);
for gf = gamma_fracs
    fprintf('\ngamma = %.1f max|p_box|\n', gf);
    fprintf(['     n | its LR/full | rank u | rank p | rank stored | err p   | |dJ|/J  |' ...
             ' diff u (in I_ref) | read  | final / oracle  | time LR (full)\n']);
    for n = ns
        S0 = bb_lr_setup(bb_laplace_fd(n, false));     % no n x n object
        [ydA, ydB] = bb_target_lowrank(S0.x);
        o = struct('r_f', r_f); has_ref = n <= ref_max; gamma = 0;
        if has_ref
            S = bb_laplace_fd(n); yd = ydA*ydB';
            if gf > 0, r0 = bb_pdas_full(S, yd, beta); gamma = gf*max(abs(r0.p(:))); end
            Sd = S; Sd.kinv = S.kinv_dense; Sd.kinv2 = S.kinv2_dense;   % dense products
            tr_dst = inf; tr_den = inf;
            for rep = 1:n_rep
                tic; ref = bb_pdas_full(S, yd, beta, gamma); tr_dst = min(tr_dst, toc);
                tic; refd = bb_pdas_full(Sd, yd, beta, gamma); tr_den = min(tr_den, toc);
            end
            tr = min(tr_dst, tr_den);
        elseif gf > 0
            [A0, B0] = bb_pdas_lowrank(S0, ydA, ydB, beta, 0, o);
            gamma = gf*max(max(abs(A0*B0')));
        end
        tl = inf;
        for rep = 1:n_rep
            tic; [A, B, h] = bb_pdas_lowrank(S0, ydA, ydB, beta, gamma, o); tl = min(tl, toc);
        end
        its = numel(h.read); rd = max(h.read);
        if has_ref
            p = A*B'; u = bb_control_law(p, beta, gamma); y = S.kinv(u);
            J = 0.5*sum((y(:) - yd(:)).^2) + beta/2*sum(u(:).^2) + gamma*sum(abs(u(:)));
            dif = abs(u - ref.u) > 1e-3;
            [~, Iref] = bb_active_sets(ref.p, beta, gamma);
            Rf = bb_pattern_runs(A, B, beta, gamma, -1, 1, struct('oracle', true));
            ku = bb_erank(ref.u, 1e-6); kp = bb_erank(ref.p, 1e-6);
            ep = norm(p - ref.p, 'fro')/norm(ref.p, 'fro'); dJ = abs(J - ref.J)/ref.J;
            fprintf('  %4d |   %2d / %2d   |  %4d  |  %4d  |    %4d     | %7.1e | %7.1e | %6d (%6d)   | %4.1f%% | %5.2f%% / %5.2f%% | %.2f s (%.2f s)\n', ...
                n, its, ref.its, ku, kp, size(A, 2), ep, dJ, nnz(dif), nnz(dif & Iref), 100*rd, ...
                100*Rf.reads/n^2, 100*Rf.reads_oracle/n^2, tl, tr);
            A_tab(end+1, :) = [gf, n, its, ref.its, ku, kp, size(A, 2), ep, dJ, nnz(dif), ...
                nnz(dif & Iref), rd, Rf.reads_oracle/Rf.reads, tl, tr]; %#ok<SAGROW>
            clear p u y yd S Sd ref refd
        else
            fprintf('  %4d |   %2d /  -   |    -   |    -   |    %4d     |    -    |    -    |        -          | %4.1f%% |        -        | %.2f s\n', ...
                n, its, size(A, 2), 100*rd, tl);
            A_tab(end+1, :) = [gf, n, its, NaN, NaN, NaN, size(A, 2), NaN, NaN, NaN, NaN, rd, NaN, tl, NaN]; %#ok<SAGROW>
        end
    end
end

B_tab = zeros(0, 5);
if do_truncation
    n = n_trunc;
    fprintf('\nPart B: control truncated to rank r after every PDAS iteration, n = %d (gamma = 0)\n', n);
    fprintf('  method              | its | L1 error of u | violation of the bounds\n');
    S = bb_laplace_fd(n); [ydA, ydB] = bb_target_lowrank(S.x); yd = ydA*ydB';
    ref = bb_pdas_full(S, yd, beta); nu = sum(abs(ref.u(:)));
    for r = ranks_trunc
        o = bb_pdas_truncated(S, yd, beta, 0, r);
        e1 = sum(abs(o.u(:) - ref.u(:)))/nu;
        fprintf('  control of rank %3d | %3d |    %.1e    |  %.2f\n', r, o.its, e1, o.viol);
        B_tab(end+1, :) = [r, o.its, e1, o.viol, 2*r/n]; %#ok<SAGROW>
    end
    S0 = bb_lr_setup(bb_laplace_fd(n, false));
    [A, B, h] = bb_pdas_lowrank(S0, ydA, ydB, beta, 0, struct('r_f', r_f));
    u = bb_control_law(A*B', beta, 0);
    e1 = sum(abs(u(:) - ref.u(:)))/nu; viol = max([0; u(:) - 1; -1 - u(:)]);
    fprintf('  low-rank PDAS       | %3d |    %.1e    |  %.2f\n', numel(h.read), e1, viol);
    B_tab(end+1, :) = [0, numel(h.read), e1, viol, 2*size(A, 2)/n];
end
save(bb_results_file('ex02_elliptic_2d'), 'ns', 'beta', 'gamma_fracs', 'r_f', 'A_tab', 'B_tab');
