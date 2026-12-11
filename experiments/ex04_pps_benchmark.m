%EX04_PPS_BENCHMARK  Table "Benchmark of Pearson, Porcelli and Stoll" (tab:pps), Section 7,
%   "A parabolic benchmark".
%
%   Heat-equation benchmark of J. W. Pearson, M. Porcelli, M. Stoll, Numer. Linear Algebra
%   Appl. 27 (2020) e2276, Section 5.3:
%       min 1/2 |y - y_d|^2 + beta/2 |u|^2 + gamma |u|_1,   y_t - Delta y = u in (0,1)^2,
%       T = 1, y(0) = 0, y_d = sin(pi x1) sin(pi x2), gamma = 1e-2, -2 <= u <= 1.5.
%   Low-rank PDAS (bb_heat_pdas_lowrank: 5-point differences, exponential integrator) on
%   every case; the interior-point method of that paper (bb_ipm_pps: Q1 elements, implicit
%   Euler, preconditioned GMRES) where n <= ipm_max. The two solvers discretize the problem
%   differently, so they are compared on time and memory, and on the fraction of space-time
%   where u = ub (the same up to discretization effects).
%   The IPM is run until the relative optimality residual of the nonsmooth problem is below
%   tol_kkt; the time at which the stopping test of the paper is first met is also printed.
%   Columns: iterations, TT ranks of p (x1 | x2 | t, relative accuracy 1e-6), fraction of p
%   read, time and memory of the stored adjoint of the low-rank solver; time and memory
%   (estimate) of the IPM; fraction of space-time where u = ub.
%   Runtime: about 2 minutes for the low-rank solver; the IPM takes about 1 minute at
%   n = 63 and about 25 minutes at n = 255 (set ipm_max = 63 to skip it).

clear; addpath(genpath(fullfile(fileparts(mfilename('fullpath')), '..', 'src')));
% ---------------------------------------------------------------- parameters
T = 1; gamma = 1e-2; ua = -2; ub = 1.5;
% cases: one row [n nt beta] per line of the table
cases = [  63 100 1e-6;
           63 100 1e-2;
          255 100 1e-6;
          255 100 1e-4;
         1023 200 1e-6;
         1023 200 1e-4;
         2047 200 1e-6;
         2047 200 1e-4];
ipm_cases = [63 100 1e-6; 63 100 1e-2; 255 100 1e-6];   % cases where the IPM is run
tol_kkt = 1e-6;          % accuracy required from the IPM
% ---------------------------------------------------------------------------

fprintf('\nEX04  heat benchmark of Pearson-Porcelli-Stoll: T = %g, gamma = %g, u in [%g, %g]\n', T, gamma, ua, ub);
fprintf('     n   nt  beta  | its | TT ranks p | read | time LR (memory p)  | IPM: time (memory)    time (test of PPS) | u = ub: LR   IPM\n');
opts = struct('ua', ua, 'ub', ub);
Tab = zeros(0, 14);
for c = 1:size(cases, 1)
    n = cases(c, 1); nt = cases(c, 2); beta = cases(c, 3);
    H = bb_heat_setup(n, nt, T); [ydA, ydB] = bb_heat_target_pps(H);
    tic; [PA, PB, hist] = bb_heat_pdas_lowrank(H, ydA, ydB, beta, gamma, opts); tl = toc;
    rtt = bb_slices_tt_ranks(PA, PB, 1e-6);
    mem_lr = 8*sum(cellfun(@numel, PA) + cellfun(@numel, PB))/2^20;   % MB
    nub = 0;                                         % fraction of space-time where u = ub
    for k = 1:nt, nub = nub + nnz(bb_control_law(PA{k}*PB{k}', beta, gamma, ua, ub) == ub); end
    fub = nub/(n^2*nt);
    s_ipm = '          -                     -          ';
    ti = NaN; tp = NaN; mem = NaN; fub_ipm = NaN;
    if ismember([n nt beta], ipm_cases, 'rows')
        o = bb_ipm_pps(n, nt, T, beta, gamma, ua, ub, struct('tol_kkt', tol_kkt));
        ti = o.t(1); mem = 8*o.mem/2^20; fub_ipm = mean(o.u(:) > ub - 1e-4);
        if ~isnan(o.its_paper), tp = o.hist(o.its_paper, 7); end
        s_ipm = sprintf('%8.1f s (%6.0f MB)   %8.1f s       ', ti, mem, tp);
    end
    fprintf('  %4d %4d  %.0e | %3d |  (%2d,%2d)   | %3.0f%% | %6.1f s (%5.1f MB) | %s |        %5.1f%% %5.1f%%\n', ...
        n, nt, beta, numel(hist.read), rtt, 100*max(hist.read), tl, mem_lr, s_ipm, 100*fub, 100*fub_ipm);
    Tab(end+1, :) = [n, nt, beta, numel(hist.read), rtt, max(hist.read), tl, mem_lr, ti, mem, tp, fub, fub_ipm]; %#ok<SAGROW>
    clear PA PB
end
save(bb_results_file('ex04_pps_benchmark'), 'T', 'gamma', 'ua', 'ub', 'cases', 'tol_kkt', 'Tab');
