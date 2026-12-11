%EX01_MODEL_PROBLEM  Figures 1 and 2 of the paper (Section 3): the elliptic model problem.
%
%   min 1/2 |y - y_d|^2 + beta/2 |u|^2   s.t.  -Delta y = u in (0,1)^2,  y = 0 on the
%   boundary,  -1 <= u <= 1,  with the rank-2 target y_d of bb_target_lowrank.
%   The problem is solved on the full grid (bb_pdas_full). The script plots the target, the
%   optimal state, control and adjoint (Figure 1) and their normalized singular values
%   (Figure 2), and prints their numerical ranks: the control is bang-bang and has high
%   rank, while the adjoint is smooth and has low rank.
%   Runtime: a few seconds.

clear; addpath(genpath(fullfile(fileparts(mfilename('fullpath')), '..', 'src')));
% ---------------------------------------------------------------- parameters
n = 255;                 % interior grid points per direction
beta = 1e-6;             % Tikhonov weight
ua = -1; ub = 1;         % control bounds
do_plots = true;
% ---------------------------------------------------------------------------

S = bb_laplace_fd(n);
[ydA, ydB] = bb_target_lowrank(S.x); yd = ydA*ydB';
ref = bb_pdas_full(S, yd, beta, 0, struct('ua', ua, 'ub', ub));
fprintf('\nEX01  elliptic model problem, n = %d, beta = %.0e: %d PDAS iterations, J = %.6e\n', ...
    n, beta, ref.its, ref.J);

fields = {yd, ref.y, ref.u, ref.p};
names = {'target y_d', 'state y', 'control u', 'adjoint p'};
fprintf('  numerical rank at relative accuracy 1e-6:');
sv = cell(1, 4);
for k = 1:4
    s = svd(fields{k}); sv{k} = s/s(1);
    fprintf('  %s %d', names{k}, nnz(sv{k} > 1e-6));
end
fprintf('\n');

if do_plots
    figure('Name', 'ex01: fields (Figure 1)');
    for k = 1:4
        subplot(1, 4, k); imagesc(S.x, S.x, fields{k}'); axis xy equal tight; colorbar;
        title(names{k}); xlabel('x_1'); ylabel('x_2');
    end
    figure('Name', 'ex01: singular values (Figure 2)');
    for k = 1:4, semilogy(sv{k}, 'LineWidth', 1.2); hold on; end
    ylim([1e-16 2]); grid on; legend(names, 'Location', 'northeast');
    xlabel('index'); ylabel('\sigma_k / \sigma_1');
end

x = S.x; u = ref.u; y = ref.y; p = ref.p; its = ref.its; %#ok<NASGU>
save(bb_results_file('ex01_model_problem'), 'n', 'beta', 'x', 'yd', 'y', 'u', 'p', 'sv', 'its');
