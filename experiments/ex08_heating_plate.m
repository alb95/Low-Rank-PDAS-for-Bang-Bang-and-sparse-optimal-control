%EX08_HEATING_PLATE  Table "Heating applications", top (tab:app), and Figure "Steel plate"
%   (fig:plate), Section 7, "An application: heating with an array of heaters".
%
%   A steel plate (10 cm x 10 cm x 5 mm) is heated from below by an 8 x 8 array of heaters
%   (0 <= q <= 30 W/cm^2; energy is paid for through the L1 term) that must reproduce the
%   temperature field of a moving laser-like source (peak 100 W/cm^2, radius 1 cm, one lap
%   of a circle of radius 2.5 cm in 60 s). Heat is lost through the faces (reaction term)
%   and the edges (Robin conditions). Model and nondimensionalization: bb_app_heating.
%   Solver: continuation in beta (betas, warm start) on the coarsest grid; on every finer
%   grid nested iteration: the previous solution, interpolated (bb_heat_interp_lr), is the
%   initial guess and only beta = 1e-6 is solved. The full-grid PDAS (n^2*nt <= ref_max)
%   uses the same initial guesses and betas.
%   Columns: PDAS iterations (low-rank / full), TT ranks of p (x1 | x2 | t) and largest slice
%   rank, relative error of p and of the cost, energy, fraction of heater area and time at
%   full power, temperature rise at the centre of the source (heaters / target, averaged
%   over the second half of the time interval), fraction of p read, time (this grid only).
%   The figure shows the last grid of the list.
%   Runtime: about 3 minutes.

clear; addpath(genpath(fullfile(fileparts(mfilename('fullpath')), '..', 'src')));
% ---------------------------------------------------------------- parameters
cases = [63 60; 127 120; 255 240; 511 240; 1023 240];   % [n nt]; 1023: h = 0.1 mm, tau = 0.25 s
phys = struct('q_max', 3e5);   % physical parameters, see bb_app_heating (W/m^2, m, s, ...)
gamma = 3e-3;                  % price of energy (nondimensional)
betas = 10.^(-2:-0.5:-6);      % continuation on the coarsest grid
ref_max = 2e7;                 % full-grid reference only if n^2*nt <= ref_max
do_plots = true;
% ---------------------------------------------------------------------------

fprintf('\nEX08  heating a steel plate with an 8 x 8 heater array (gamma = %.1e, beta down to %.0e)\n', gamma, betas(end));
fprintf('     n   nt  | its LR/full | TT ranks (slice) | err p   | dJ/J     | energy   | full power | spot: heaters / target | read  | time LR (full)\n');
Tab = zeros(0, 16);
for c = 1:size(cases, 1)
    n = cases(c, 1); nt = cases(c, 2);
    [H, ydA, ydB, mask, P] = bb_app_heating(n, nt, phys);
    opts = struct('ua', 0, 'ub', P.ub, 'mask', {mask});
    if c == 1
        q0 = {}; bl = betas;
    else
        [qa, qb] = bb_heat_interp_lr(Hprev, PA, PB, H); q0 = {qa, qb}; bl = betas(end);
    end
    tic; q = q0; its = 0; rd = 0;                    % low-rank solver
    for beta = bl
        opts.p0 = q;
        [PA, PB, hist] = bb_heat_pdas_lowrank(H, ydA, ydB, beta, gamma, opts);
        q = {PA, PB}; its = its + numel(hist.read); rd = max(rd, max(hist.read));
    end
    tl = toc; Hprev = H;
    % physical quantities, by a forward sweep (one time slice in memory)
    [~, ip] = min(abs(H.x - P.cx'), [], 1); [~, jp] = min(abs(H.x - P.cy'), [], 1);
    ks = round([0.3 0.6 0.9]*nt);
    o = bb_heat_sweep(H, PA, PB, ydA, ydB, betas(end), gamma, 0, P.ub, mask, ks, [ip(:) jp(:)]);
    E = sum(o.u_sum)*P.power_scale*(H.h*P.L)^2*H.tau*P.time_scale;     % J
    half = round(nt/2):nt;
    spot = P.dT_ref*[mean(o.y_probe(half)), mean(o.yd_probe(half))];   % K
    on = mean(o.u_on);
    rtt = bb_slices_tt_ranks(PA, PB, 1e-6);
    ep = NaN; dJ = NaN; its_ref = NaN; tr = NaN;
    if n^2*nt <= ref_max                             % full-grid reference
        Yd = bb_slices_full(ydA, ydB); M = mask{1}*mask{2}';
        if isempty(q0), p = []; else, p = bb_slices_full(q0{1}, q0{2}); end
        tic; its_ref = 0;
        for beta = bl
            r = bb_heat_pdas_full(H, Yd, beta, gamma, struct('ua', 0, 'ub', P.ub, 'mask', M, 'p0', p));
            p = r.p; its_ref = its_ref + r.its;
        end
        tr = toc;
        Pl = bb_slices_full(PA, PB); ep = norm(Pl(:) - r.p(:))/norm(r.p(:)); dJ = (o.J - r.J)/r.J;
        clear Pl Yd p r
    end
    fprintf('  %4d %4d  |   %3d / %3s |  (%2d,%2d) (%2d)    | %7.1e | %+8.1e | %5.1f kJ |   %4.1f%%    |    %3.0f K / %3.0f K       | %3.0f%% | %.1f s (%.1f s)\n', ...
        n, nt, its, num2str(its_ref), rtt, max(hist.rank_p), ep, dJ, E/1e3, 100*on, spot, 100*rd, tl, tr);
    Tab(end+1, :) = [n, nt, its, its_ref, rtt, max(hist.rank_p), ep, dJ, E, on, spot, rd, tl, tr]; %#ok<SAGROW>
end
save(bb_results_file('ex08_heating_plate'), 'cases', 'phys', 'gamma', 'betas', 'Tab');

if do_plots     % last grid: heater power and temperature at three times, spot temperature
    xs = 100*P.L*H.x; tt = P.time_scale*H.t; W = P.power_scale/1e4;   % cm, s, W/cm^2
    th = linspace(0, 2*pi, 200); cr = 100*P.L*(0.5 + P.track_radius/P.L*[cos(th); sin(th)]);
    figure('Name', 'ex08: steel plate (figure fig:plate)');
    for j = 1:3
        subplot(2, 4, j); imagesc(xs, xs, W*o.U{j}'); axis xy equal tight; caxis([0 W*P.ub]); colorbar;
        hold on; plot(cr(1,:), cr(2,:), 'w:'); plot(100*P.L*P.cx(ks(j)), 100*P.L*P.cy(ks(j)), 'wo', 'MarkerSize', 12);
        title(sprintf('heater power (W/cm^2), t = %.0f s', tt(ks(j))));
        subplot(2, 4, 4 + j); imagesc(xs, xs, P.dT_ref*o.Y{j}'); axis xy equal tight; colorbar;
        hold on; plot(cr(1,:), cr(2,:), 'w:'); title(sprintf('temperature rise (K), t = %.0f s', tt(ks(j))));
    end
    subplot(2, 4, 4); plot(tt, P.dT_ref*o.yd_probe, tt, P.dT_ref*o.y_probe, 'LineWidth', 1.2); grid on;
    xlabel('t (s)'); ylabel('K'); legend('target (moving source)', 'heater array'); title('temperature at the spot centre');
    subplot(2, 4, 8); plot(tt, 100*o.u_on, 'LineWidth', 1.2); grid on;
    xlabel('t (s)'); ylabel('%'); title('heater area at full power');
end
