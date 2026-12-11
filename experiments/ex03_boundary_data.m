%EX03_BOUNDARY_DATA  Table "Elliptic model problem with Dirichlet data or a full-rank
%   target" (tab:bc) and Remark "Non-homogeneous Dirichlet data" (Sections 5 and 7).
%
%   Elliptic model problem (bang-bang, beta = 1e-6) with
%   1-4. Dirichlet data y = g on the boundary: g = 0, smooth, with jumps, random.
%        With the 5-point stencil the data enter as a source f_g on the first and last rows
%        and columns, so rank(f_g) <= 4 and y = K^{-1}(u) + K^{-1}(f_g): the problem is the
%        homogeneous one with the target y_d - K^{-1}(f_g). The solver is unchanged; only
%        the target term gets the low-rank factors of K^{-1}(f_g) (bb_kinv_lr).
%   5.   a target that is not of low rank: the indicator of a rotated ellipse (compressed
%        once on the grid by an SVD).
%   Columns: rank of the target term K^{-1}(y_d - y_g) (tolerance 1e-8), rank of the
%   reference adjoint (1e-6) and of the adjoint stored by the low-rank solver, iterations,
%   relative error of p, nodes where the controls differ by more than 1e-3, time (best of
%   n_rep runs).
%   Runtime: about 2 minutes.

clear; addpath(genpath(fullfile(fileparts(mfilename('fullpath')), '..', 'src')));
% ---------------------------------------------------------------- parameters
ns = 1023;               % grid sizes (the paper uses n = 1023)
ref_max = 1023;          % full-grid reference up to this n
beta = 1e-6;
amp_g = 0.05;            % size of the boundary data (the state is O(0.05) for |u| <= 1)
n_rep = 3;               % timing: best of n_rep runs
% ---------------------------------------------------------------------------

cases = {'g = 0', 'g smooth', 'g with jumps', 'g random', 'ellipse target'};
fprintf('\nEX03  boundary data and a full-rank target (beta = %.0e, |g| ~ %.2f)\n', beta, amp_g);
fprintf('  case              n  | rank target term | rank p ref/LR | its LR/full | err p   | diff u | time LR (full)\n');
Tab = zeros(0, 10);
for c = 1:numel(cases)
    for n = ns
        S0 = bb_lr_setup(bb_laplace_fd(n, false)); x = S0.x; h = S0.h;
        e1 = zeros(n, 1); e1(1) = 1; en = flipud(e1);
        [ydA, ydB] = bb_target_lowrank(x);
        % boundary data on the four sides: W (x1 = 0), E (x1 = 1), S (x2 = 0), N (x2 = 1)
        switch c
            case {1, 5}
                gW = 0*x; gE = 0*x; gS = 0*x; gN = 0*x;
            case 2
                gf = @(a, b) amp_g*cos(pi*a).*(1 + b);
                gW = gf(0, x); gE = gf(1, x); gS = gf(x, 0); gN = gf(x, 1);
            case 3
                gW = amp_g*ones(n, 1); gE = 0*x; gS = 0*x; gN = 0*x;   % jumps at two corners
            case 4
                rng(1); gW = amp_g*randn(n, 1); gE = amp_g*randn(n, 1);
                gS = amp_g*randn(n, 1); gN = amp_g*randn(n, 1);
        end
        if c == 5                                         % rotated ellipse, compressed once
            [X1, X2] = ndgrid(x, x); th = pi/6;
            a1 = (X1 - .5)*cos(th) + (X2 - .5)*sin(th); a2 = -(X1 - .5)*sin(th) + (X2 - .5)*cos(th);
            Yd = 3*((a1/.3).^2 + (a2/.15).^2 <= 1) - 1;
            [U, s, V] = svd(Yd); s = diag(s); k = nnz(s > 1e-12*s(1));
            ydA = U(:, 1:k).*s(1:k)'; ydB = V(:, 1:k); clear X1 X2 a1 a2 U V Yd
        end
        if c >= 2 && c <= 4
            % f_g = h^{-2} (e1 gW' + en gE' + gS e1' + gN en'), rank <= 4; y_g = K^{-1}(f_g)
            FA = [e1, en, gS, gN]/h^2; FB = [gW, gE, e1, en];
            [GA, GB] = bb_kinv_lr(S0, FA, FB, 1e-12);
            tA = [ydA, -GA]; tB = [ydB, GB];               % target y_d - y_g
        else
            tA = ydA; tB = ydB;
        end
        [KA, ~] = bb_kinv_lr(S0, tA, tB, 1e-8); rt = size(KA, 2);   % rank of the target term
        tl = inf;
        for rep = 1:n_rep
            tic; [A, B, hst] = bb_pdas_lowrank(S0, tA, tB, beta, 0); tl = min(tl, toc);
        end
        if n <= ref_max
            S = bb_laplace_fd(n); yd = tA*tB'; tr = inf;
            for rep = 1:n_rep, tic; ref = bb_pdas_full(S, yd, beta); tr = min(tr, toc); end
            p = A*B'; u = bb_control_law(p, beta, 0); kp = bb_erank(ref.p, 1e-6);
            ep = norm(p - ref.p, 'fro')/norm(ref.p, 'fro'); nd = nnz(abs(u - ref.u) > 1e-3);
            fprintf('  %-14s %5d  |      %4d        |   %3d / %3d   |   %2d / %2d   | %7.1e | %6d | %.2f s (%.2f s)\n', ...
                cases{c}, n, rt, kp, size(A, 2), numel(hst.read), ref.its, ep, nd, tl, tr);
            Tab(end+1, :) = [c, n, rt, kp, size(A, 2), numel(hst.read), ref.its, ep, tl, tr]; %#ok<SAGROW>
            clear S yd ref p u
        else
            fprintf('  %-14s %5d  |      %4d        |     - / %3d   |   %2d /  -   |    -    |    -   | %.2f s\n', ...
                cases{c}, n, rt, size(A, 2), numel(hst.read), tl);
            Tab(end+1, :) = [c, n, rt, NaN, size(A, 2), numel(hst.read), NaN, NaN, tl, NaN]; %#ok<SAGROW>
        end
    end
end
save(bb_results_file('ex03_boundary_data'), 'cases', 'ns', 'beta', 'amp_g', 'Tab');
