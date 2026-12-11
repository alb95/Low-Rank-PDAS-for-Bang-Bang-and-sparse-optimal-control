%EX05_HEAT_2D  Table "Heat equation in two space dimensions" (tab:heat) and Figure
%   "bang-off-bang control" (fig:hard), Section 7, "Large-scale problems".
%
%   y_t - Delta y = u in (0,1)^2 x (0,T), T = 0.1, -1 <= u <= 1, beta = 1e-6, with three
%   targets that are not separable in space (bb_heat_target_hard): a pulsating ring, a
%   rotating ellipse and three moving sources (amplitude 0.5, background -0.05, so that the
%   targets change sign and the control switches all over space-time).
%   For every target and grid two problems are solved from zero:
%     box      gamma = 0 (bang-bang)                          top of the table
%     sparse   gamma = 0.1 max|p_box| (bang-off-bang)         bottom of the table
%   with the low-rank solver (bb_heat_pdas_lowrank) and, where n^2*nt <= ref_max, with the
%   full-grid PDAS (bb_heat_pdas_full).
%   Columns: iterations (low-rank / full), largest slice rank of p, TT ranks of p
%   (x1 | x2 | t, relative accuracy 1e-6), largest rank of the target slices, fraction of
%   p read (largest over the iterations), storage 2r/n of the adjoint relative to the full
%   array (r: largest slice rank), relative error of p (if full), time (low-rank / full).
%   For the sparse problem also the fractions of space-time where u = ub, ua, 0, and where
%   u is linear in p (inactive set).
%   The figure shows the sparse control on the first grid of the list.
%   Runtime: about 10 minutes up to n = 1023; each row with n = 4095 takes 6 to 11 minutes
%   plus the compression of the target (remove the last row of cases to skip them).

clear; addpath(genpath(fullfile(fileparts(mfilename('fullpath')), '..', 'src')));
% ---------------------------------------------------------------- parameters
kinds = {'ring', 'ellipse', 'sources'};
amp = 0.5; bg = -0.05;               % target amplitude and background
T = 0.1; beta = 1e-6; ua = -1; ub = 1;
gamma_frac = 0.1;                    % sparse problem: gamma = gamma_frac * max|p_box|
cases = [127 64; 255 128; 1023 128; 4095 256];   % [n nt]; the first one is used for the figure
ref_max = 255^2*128;                 % full-grid reference only if n^2*nt <= ref_max
do_plots = true;
% ---------------------------------------------------------------------------

fprintf('\nEX05  heat equation in 2D (T = %g, beta = %.0e, amp %g, bg %g), box and sparse (gamma = %.1f max|p_box|)\n', ...
    T, beta, amp, bg, gamma_frac);
fprintf(['  target     n   nt  problem | its LR/full | slice rank | TT ranks p | rank y_d | read  | storage | err p   |' ...
         ' time LR (full)   | u = ub   ua     0   linear\n']);
opts = struct('ua', ua, 'ub', ub);
Tab = zeros(0, 19); fig = struct();
for q = 1:numel(kinds)
    for c = 1:size(cases, 1)
        n = cases(c, 1); nt = cases(c, 2); H = bb_heat_setup(n, nt, T);
        [ydA, ydB, info] = bb_heat_target_hard(H, kinds{q}, [], amp, bg);
        has_ref = n^2*nt <= ref_max; gamma = 0;
        if has_ref, Yd = bb_slices_full(ydA, ydB); end
        for g = 1:2
            if g == 2                                 % gamma from the box solution
                mx = 0; for k = 1:nt, mx = max(mx, max(max(abs(PA{k}*PB{k}')))); end
                gamma = gamma_frac*mx;
            end
            its_ref = NaN; ep = NaN; tr = NaN;
            if has_ref
                tic; ref = bb_heat_pdas_full(H, Yd, beta, gamma, opts); tr = toc; its_ref = ref.its;
            end
            tic; [PA, PB, hist] = bb_heat_pdas_lowrank(H, ydA, ydB, beta, gamma, opts); tl = toc;
            rtt = bb_slices_tt_ranks(PA, PB, 1e-6); rs = max(hist.rank_p);
            cnt = zeros(1, 4);                        % u = ub, ua, 0, linear (slice by slice)
            for k = 1:nt
                u = bb_control_law(PA{k}*PB{k}', beta, gamma, ua, ub);
                cnt = cnt + [nnz(u == ub), nnz(u == ua), nnz(u == 0), nnz(u ~= ub & u ~= ua & u ~= 0)];
            end
            fr = cnt/(n^2*nt);
            if has_ref
                P = bb_slices_full(PA, PB); ep = norm(P(:) - ref.p(:))/norm(ref.p(:)); clear P ref
            end
            if g == 2 && c == 1                       % data for the figure
                fig.(kinds{q}) = struct('PA', {PA}, 'PB', {PB}, 'ydA', {ydA}, 'ydB', {ydB}, 'gamma', gamma);
                fig.H = H;
            end
            lab = {'box', 'sparse'};
            fprintf('  %-8s %5d %4d  %-6s  |   %2d / %3s  |    %3d     | (%3d,%3d)  |   %3d    | %4.1f%% | %.1e | %7.1e | %6.1f s (%5.1f s) | %5.1f%% %5.1f%% %5.1f%% %5.2f%%\n', ...
                kinds{q}, n, nt, lab{g}, numel(hist.read), num2str(its_ref), rs, rtt, max(info.rank), ...
                100*max(hist.read), 2*rs/n, ep, tl, tr, 100*fr);
            Tab(end+1, :) = [q, n, nt, g, gamma, numel(hist.read), its_ref, rs, rtt, max(info.rank), ...
                max(hist.read), 2*rs/n, ep, tl, tr, fr(1:3)]; %#ok<SAGROW>
        end
        clear Yd ydA ydB PA PB
    end
end
save(bb_results_file('ex05_heat_2d'), 'kinds', 'amp', 'bg', 'T', 'beta', 'gamma_frac', 'cases', 'Tab');

if do_plots       % sparse control: regions u = ub (red), u = ua (blue) at three times
    H = fig.H; ks = round([0.2 0.5 0.8]*H.nt);
    figure('Name', 'ex05: sparse control (figure fig:hard)');
    for q = 1:numel(kinds)
        F = fig.(kinds{q});
        for j = 1:3
            k = ks(j); u = bb_control_law(F.PA{k}*F.PB{k}', beta, F.gamma, ua, ub);
            subplot(numel(kinds), 3, 3*(q-1) + j);
            imagesc(H.x, H.x, u'); axis xy equal tight; caxis([ua ub]); hold on;
            contour(H.x, H.x, (F.ydA{k}*F.ydB{k}')', [0 0], 'k--');
            title(sprintf('%s, t = %.3f', kinds{q}, H.t(k)));
        end
    end
    colormap([0 0 1; 1 1 1; 1 0 0]);   % blue: u = ua, white: u = 0, red: u = ub
end
