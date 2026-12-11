function [PA, PB, hist] = bb_heat_pdas_lowrank(H, ydA, ydB, beta, gamma, opts)
%BB_HEAT_PDAS_LOWRANK  Low-rank PDAS for the heat equation in two space dimensions
%   (Section 5 of the paper, "The low-rank method in space-time").
%
%   [PA, PB, hist] = BB_HEAT_PDAS_LOWRANK(H, ydA, ydB, beta, gamma, opts)
%
%   Problem:  min 1/2 |y - y_d|^2 + beta/2 |u|^2 + gamma |u|_1,   y = Phi(u),  ua <= u <= ub,
%   with Phi the space-time solution operator of bb_heat_setup (n x n grid, nt time steps).
%   The only unknown is the adjoint, stored by time slices in factored form,
%   p(:,:,k) = PA{k}*PB{k}'. The control is never stored.
%
%   Inputs
%     H         bb_heat_setup(n, nt, T, bc)
%     ydA, ydB  target by time slices, y_d(:,:,k) = ydA{k}*ydB{k}' (cell arrays of length nt)
%     beta      Tikhonov weight;  gamma  L1 weight (default 0)
%     opts      struct, all fields optional:
%                 ua, ub  control bounds (-1, 1)
%                 r_f     sine frequencies per direction kept in step (ii) (48)
%                 r_s     sine frequencies per direction in step (iii) (20)
%                 tol     relative accuracy of every rounding (1e-8)
%                 tol_pcg relative tolerance of the PCG solve in step (iii) (1e-6)
%                 maxit   maximum number of PDAS iterations (40)
%                 p0      {PA, PB}: initial adjoint (warm start, e.g. continuation in beta
%                         or nested iteration); default: p = -Phi'(y_d), i.e. u = 0
%                 mask    {mx, my}: the control acts only where mx(i)*my(j) = 1 (e.g. an
%                         array of heaters). The runs are read from the smooth p and cut
%                         exactly at the edges of the region (bb_runs_mask).
%                 runs    options of bb_pattern_runs
%
%   One PDAS iteration, slice by slice:
%     (i)   read the active sets of every slice as row-wise runs (bb_pattern_runs);
%     (ii)  project the frozen control c of every slice on the first r_f eigenvectors in
%           each direction (exact, from the runs) and compute R = Phi'(Phi(c) - y_d) on the
%           factors (bb_heat_prop_lr: each time step is exact on factors, then rounding);
%     (iii) Newton correction on the thin inactive set (a surface in space-time), with
%           G = Phi'*Phi projected on r_s x r_s frequencies per slice (bb_heat_strip);
%     then p = R + correction, slice by slice, rounded to relative accuracy tol.
%
%   Output
%     PA, PB  factors of the final adjoint, by time slices
%     hist    struct with one entry per iteration:
%               hist.rank_p  largest rank of the slices of p
%               hist.nI      size of the inactive set (space-time points)
%               hist.read    fraction of the n^2*nt entries of p evaluated in step (i)
%               hist.pcg     PCG iterations in step (iii)
%               hist.time    seconds spent in [step (i) + projection, Phi and Phi',
%                            step (iii) + rounding] (one row per iteration)
if nargin < 5 || isempty(gamma), gamma = 0; end
if nargin < 6, opts = struct(); end
tol = getopt(opts, 'tol', 1e-8); maxit = getopt(opts, 'maxit', 40);
ua = getopt(opts, 'ua', -1); ub = getopt(opts, 'ub', 1);
ropts = getopt(opts, 'runs', struct());
r_f = min(getopt(opts, 'r_f', 48), H.n); Qf = H.brows(r_f, 1:H.n);
r_s = min(getopt(opts, 'r_s', 20), H.n); tol_pcg = getopt(opts, 'tol_pcg', 1e-6);
n = H.n; nt = H.nt;
sA = @(C) cellfun(H.tos, C, 'UniformOutput', false);     % physical -> spectral factors
sP = @(C) cellfun(H.froms, C, 'UniformOutput', false);   % spectral -> physical factors
msk = getopt(opts, 'mask', {});
if isempty(msk), mx = ones(n, 1); my = mx; else, mx = msk{1}(:); my = msk{2}(:); end
rows_on = find(mx);

ydAh = sA(ydA); ydBh = sA(ydB);
[PA, PB] = bb_heat_prop_lr(H, ydAh, ydBh, 'adj', tol);
PA = cellfun(@(X) -H.froms(X), PA, 'UniformOutput', false); PB = sP(PB);   % p = -Phi'(y_d)
p0 = getopt(opts, 'p0', {}); if ~isempty(p0), PA = p0{1}; PB = p0{2}; end
prev = []; stall = 0;
hist = struct('rank_p', [], 'nI', [], 'read', [], 'pcg', [], 'time', zeros(0, 3));
for it = 1:maxit
    t0 = tic;
    key = cell(nt, 1); pts = cell(nt, 1); shI = cell(nt, 1); reads = 0;
    CA = cell(nt, 1); CB = cell(nt, 1); nruns = 0;
    for k = 1:nt
        % (i) runs of slice k (with a mask: read only the rows that contain controls)
        if isempty(msk)
            Rr = bb_pattern_runs(PA{k}, PB{k}, beta, gamma, ua, ub, ropts);
        else
            Rr = bb_pattern_runs(PA{k}(rows_on, :), PB{k}, beta, gamma, ua, ub, ropts);
            Rr.row = rows_on(Rr.row); Rr.n = n; Rr = bb_runs_mask(Rr, mx, my, gamma);
        end
        key{k} = [Rr.row, Rr.j0, Rr.cat]; li = Rr.Ilin; shI{k} = Rr.shI;
        reads = reads + Rr.reads; nruns = nruns + size(key{k}, 1);
        % (ii) exact projection of c on the first r_f eigenvectors in each direction
        [CA{k}, CB{k}] = lowfreq(Qf, Qf'*bb_runs_apply(Rr, Qf), tol);
        [ii, jj] = ind2sub([n n], li(:)); pts{k} = [ii, jj];
    end
    if ~isempty(prev)                                % stopping test on the active sets
        ch = 0;
        for k = 1:nt
            if ~(isequal(size(key{k}), size(prev{k})) && isequal(key{k}, prev{k}))
                ch = ch + size(setxor(key{k}, prev{k}, 'rows'), 1);
            end
        end
        if ch <= max(5, ceil(0.01*nruns)), stall = stall + 1; else, stall = 0; end
        if ch == 0 || stall >= 2, break; end
        if it == maxit, warning('%s: maxit = %d reached without convergence', mfilename, maxit); end
    end
    prev = key; t_pat = toc(t0); t0 = tic;
    % (ii) R = Phi'(Phi(c) - y_d) on the factors
    [YA, YB] = bb_heat_prop_lr(H, sA(CA), sA(CB), 'fwd', tol);            % Phi(c)
    for k = 1:nt, YA{k} = [YA{k}, -ydAh{k}]; YB{k} = [YB{k}, ydBh{k}]; end
    [RA, RB] = bb_heat_prop_lr(H, YA, YB, 'adj', tol);
    RA = sP(RA); RB = sP(RB);
    t_prop = toc(t0); t0 = tic;
    % (iii) Newton correction on the inactive set
    rhs = cell(nt, 1); mI = 0;
    for k = 1:nt
        rhs{k} = shI{k}(:) - sum(RA{k}(pts{k}(:,1),:).*RB{k}(pts{k}(:,2),:), 2);
        mI = mI + size(pts{k}, 1);
    end
    [~, XA, XB, ncg] = bb_heat_strip(H, pts, vertcat(rhs{:}), beta, r_s, tol_pcg);
    rp = 0;
    for k = 1:nt
        [PA{k}, PB{k}] = bb_round_lr([RA{k}, XA{k}], [RB{k}, XB{k}], tol);
        rp = max(rp, size(PA{k}, 2));
    end
    hist.rank_p(end+1) = rp; hist.nI(end+1) = mI; hist.read(end+1) = reads/(n^2*nt);
    hist.pcg(end+1) = ncg; hist.time(end+1, :) = [t_pat, t_prop, toc(t0)];
end
end

function [CA, CB] = lowfreq(Qf, Ch, tol)
% c projected on the first r_f eigenvectors in both directions, Qf*Ch*Qf', rounded
[U, s, V] = svd(Ch); s = diag(s);
r = max(1, nnz(s > tol*max(s(1), realmin)));
CA = Qf*(U(:, 1:r).*s(1:r)'); CB = Qf*V(:, 1:r);
end

function v = getopt(s, f, d)
if isfield(s, f) && ~isempty(s.(f)), v = s.(f); else, v = d; end
end
