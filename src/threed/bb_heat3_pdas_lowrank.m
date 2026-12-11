function [TP, hist, D] = bb_heat3_pdas_lowrank(H, F, beta, gamma, opts)
%BB_HEAT3_PDAS_LOWRANK  Low-rank PDAS for the heat equation in three space dimensions
%   (Section 5 of the paper). Nothing of size n^3 is formed.
%
%   [TP, hist, D] = BB_HEAT3_PDAS_LOWRANK(H, F, beta, gamma, opts)
%
%   The adjoint is stored by time slices, each slice a tensor train x | y | z:
%   TP{k}.C1, TP{k}.C2, TP{k}.C3 (as in bb_pdas3_lowrank). The method combines
%   bb_pdas3_lowrank (runs of the z-planes, exact projection of the frozen control on the
%   x- and z-frequencies <= r_f) with the exact time stepping of the heat equation: in the
%   mixed basis Q_r (x) eigenbasis (x) Q_r the operator G = Phi'*Phi is a diagonal scaling
%   per step, so R_k = (G c - Phi' y_d)_k is computed exactly from the projected control by
%   a forward and a backward recursion over the time slices. The Newton correction on the
%   thin inactive set uses r_s^3 frequencies per slice (bb_heat3_strip).
%
%   Inputs
%     H      bb_heat3_setup(n, nt, T, false, bc) (Dirichlet or Robin)
%     F      F{k} = {Fx, Fy, Fz}: CP factors of the target at time slice k (bb_heat3_target)
%     beta   Tikhonov weight;  gamma  L1 weight (scalar, or one value per time slice)
%     opts   r_f (32), r_s (12), tol (1e-8), maxit (40), ua (-1), ub (1), tol_pcg (1e-6),
%            runs (options of bb_pattern_runs),
%            p0 (warm start: cell array of TT slices, e.g. from bb_tt3_interp),
%            mask ({} or {mx, my, mz}: the control acts only on the tensor-product region
%              mx(i) my(j) mz(z) = 1; planes with mz = 0 are not read, the runs of the
%              others are cut at the edges of the region, bb_runs_mask),
%            source (false; true: F is a source s and the target is y_d = Phi(s), so
%              Phi'(y_d) = G(s) is computed exactly by the recursions).
%
%   Output
%     TP     final adjoint, cell array of TT slices
%     hist   struct, one entry per iteration: hist.ranks (largest TT ranks of the slices),
%            hist.nI (size of the inactive set), hist.read (fraction of p evaluated),
%            hist.pcg (PCG iterations), hist.time (seconds for [steps (i)-(ii), step (iii)])
%     D      diagnostics of the final control, exact from the runs and the inactive set:
%            D.usum(k) = sum of u over time slice k, D.ufull(k) = number of points at ub
if nargin < 4 || isempty(gamma), gamma = 0; end
if nargin < 5, opts = struct(); end
n = H.n; nt = H.nt; tau = H.tau; nz = H.nz;
r_f = min(getopt(opts, 'r_f', 32), n); r_s = min(getopt(opts, 'r_s', 12), r_f);
r_fz = min(getopt(opts, 'r_fz', r_f), nz); r_sz = min(getopt(opts, 'r_sz', r_s), r_fz);
gam = gamma(:); if isscalar(gam), gam = gam*ones(nt, 1); end
tol = getopt(opts, 'tol', 1e-8); maxit = getopt(opts, 'maxit', 40);
ua = getopt(opts, 'ua', -1); ub = getopt(opts, 'ub', 1);
ropts = getopt(opts, 'runs', struct()); tol_pcg = getopt(opts, 'tol_pcg', 1e-6);
Qr = H.brows(r_f, 1:n); Qs = H.brows(r_s, 1:n); lam = H.lam; Qz = H.browsz(r_fz, 1:nz);
msk = getopt(opts, 'mask', {}); is_src = getopt(opts, 'source', false);
if isempty(msk), mx = true(n, 1); my = mx; mz = true(nz, 1); else, mx = msk{1}(:) ~= 0; my = msk{2}(:) ~= 0; mz = msk{3}(:) ~= 0; end
rows_on = find(mx); Vb = H.brows(n, 1:n);      % full 1D basis (y direction back to physical)
Lp = lam + reshape(lam(1:r_f), 1, r_f) + reshape(H.lamz(1:r_fz), 1, 1, r_fz);   % (b, a, c)
zon = find(mz)';                                 % planes where the control acts
E3 = exp(-tau*Lp); S3 = exp(-H.sfac*tau*Lp);
% Phi'(yd) in the mixed spectral basis, slice by slice (backward recursion)
PYd = cell(nt, 1); Yh = cell(nt, 1);
for k = 1:nt
    Fk = F{k}; Yh{k} = zeros(n, r_f, r_fz);
    Fyh = H.tos(Fk{2}); Fxh = Qr'*Fk{1}; Fzh = Qz'*Fk{3};
    for r = 1:size(Fyh, 2)
        Yh{k} = Yh{k} + Fyh(:, r) .* reshape(Fxh(:, r), 1, r_f) .* reshape(Fzh(:, r), 1, 1, r_fz);
    end
end
if is_src                                    % y_d = Phi(s): forward recursion first
    y = zeros(n, r_f, r_fz);
    for k = 1:nt, y = E3.*y + tau*S3.*Yh{k}; Yh{k} = y; end
end
q = zeros(n, r_f, r_fz);
for k = nt:-1:1, q = Yh{k} + E3.*q; PYd{k} = tau*S3.*q; end
clear Yh
TP = getopt(opts, 'p0', {});
if isempty(TP)
    TP = cell(nt, 1);
    for k = 1:nt, TP{k} = bb_tt3_round_core(from_b(-PYd{k}, Vb), Qr, Qz, tol); end
end
prev = []; stall = 0; blk = 32;
hist = struct('ranks', zeros(0, 2), 'nI', [], 'read', [], 'pcg', [], 'time', zeros(0, 2));
for it = 1:maxit
    t0 = tic; key = cell(nt, nz); pts = cell(nt, 1); shI = cell(nt, 1);
    reads = 0; nruns = 0; Zh = cell(nt, 1);
    for k = 1:nt                                     % pattern of every z-plane of every slice
        [A, Bon] = bb_tt3_slices(TP{k}, zon); B = cell(nz, 1); B(zon) = Bon; gk = gam(k);
        Z = zeros(r_f*n, r_fz); Wb = zeros(r_f*n, 0); kb = []; pk = cell(nz, 1); sk = cell(nz, 1);
        for z = 1:nz
            if ~mz(z)                                % no control in this plane: u = 0
                key{k, z} = zeros(0, 3); pk{z} = zeros(0, 3); sk{z} = zeros(0, 1); continue
            end
            if isempty(msk)
                Rr = bb_pattern_runs(A, B{z}, beta, gk, ua, ub, ropts);
            else
                Rr = bb_pattern_runs(A(rows_on, :), B{z}, beta, gk, ua, ub, ropts);
                Rr.row = rows_on(Rr.row); Rr.n = n; Rr = bb_runs_mask(Rr, mx, my, gk);
            end
            key{k, z} = [Rr.row, Rr.j0, Rr.cat]; sk{z} = Rr.shI(:);
            reads = reads + Rr.reads; nruns = nruns + size(key{k, z}, 1);
            [ii, jj] = ind2sub([n n], Rr.Ilin(:)); pk{z} = [ii, jj, z*ones(numel(ii), 1)];
            W = bb_runs_apply(Rr, Qr, true);
            Wb(:, end+1) = reshape(W', [], 1); kb(end+1) = z; %#ok<AGROW>
            if numel(kb) == blk, Z = Z + Wb*Qz(kb, :); Wb = zeros(r_f*n, 0); kb = []; end
        end
        pts{k} = vertcat(pk{:}); shI{k} = vertcat(sk{:});
        if ~isempty(kb), Z = Z + Wb*Qz(kb, :); end
        Zt = permute(reshape(Z, r_f, n, r_fz), [2 1 3]);       % (j, a, c)
        Zh{k} = reshape(H.tos(reshape(Zt, n, [])), n, r_f, r_fz);   % (b, a, c)
    end
    if ~isempty(prev)
        ch = 0;
        for k = 1:nt
            for z = 1:nz
                if ~(isequal(size(key{k, z}), size(prev{k, z})) && isequal(key{k, z}, prev{k, z}))
                    ch = ch + size(setxor(key{k, z}, prev{k, z}, 'rows'), 1);
                end
            end
        end
        if ch <= max(5, ceil(0.01*nruns)), stall = stall + 1; else, stall = 0; end
        if ch == 0 || stall >= 2, break; end
        if it == maxit, warning('%s: maxit = %d reached without convergence', mfilename, maxit); end
    end
    prev = key;
    y = zeros(n, r_f, r_fz);                         % G c: forward, then backward recursion
    for k = 1:nt, y = E3.*y + tau*S3.*Zh{k}; Zh{k} = y; end
    q = zeros(n, r_f, r_fz); MR = cell(nt, 1); TR = cell(nt, 1);
    for k = nt:-1:1
        q = Zh{k} + E3.*q;
        MR{k} = from_b(tau*S3.*q - PYd{k}, Vb); TR{k} = bb_tt3_round_core(MR{k}, Qr, Qz, tol);
    end
    t_pat = toc(t0); t0 = tic;
    rhs = cell(nt, 1); mI = 0;
    for k = 1:nt
        pk = pts{k}; v = zeros(size(pk, 1), 1); zu = unique(pk(:, 3))';
        [AR, BR] = bb_tt3_slices(TR{k}, zu);
        for q3 = 1:numel(zu)
            id = pk(:, 3) == zu(q3); v(id) = sum(AR(pk(id, 1), :).*BR{q3}(pk(id, 2), :), 2);
        end
        rhs{k} = shI{k} - v; mI = mI + size(pk, 1);
    end
    [~, Xh, ncg] = bb_heat3_strip(H, pts, vertcat(rhs{:}), beta, r_s, tol_pcg, r_sz);
    r12 = [0 0];
    for k = 1:nt
        MX = zeros(r_f, n, r_fz); MX(1:r_s, :, 1:r_sz) = from_b(Xh{k}, Qs);
        TP{k} = bb_tt3_round_core(MR{k} + MX, Qr, Qz, tol); r12 = max(r12, TP{k}.r);
    end
    hist.ranks(end+1, :) = r12; hist.nI(end+1) = mI; hist.read(end+1) = reads/(n^2*nz*nt);
    hist.pcg(end+1) = ncg; hist.time(end+1, :) = [t_pat, toc(t0)];
end
if nargout > 2                               % exact diagnostics from the runs of the final p
    vals = [ub, 0, 0, 0, ua]; D.usum = zeros(nt, 1); D.ufull = zeros(nt, 1);
    for k = 1:nt
        for z = 1:nz
            kz = key{k, z}; if isempty(kz), continue; end
            len = [kz(2:end, 2); 0] - kz(:, 2);
            last = [kz(2:end, 1) ~= kz(1:end-1, 1); true]; len(last) = n - kz(last, 2) + 1;
            D.usum(k) = D.usum(k) + sum(vals(kz(:, 3))'.*len); D.ufull(k) = D.ufull(k) + sum(len(kz(:, 3) == 1));
        end
        pk = pts{k}; zu = unique(pk(:, 3))'; [AP, BP] = bb_tt3_slices(TP{k}, zu);
        for q3 = 1:numel(zu)
            id = pk(:, 3) == zu(q3); pv = sum(AP(pk(id, 1), :).*BP{q3}(pk(id, 2), :), 2);
            D.usum(k) = D.usum(k) + sum(bb_control_law(pv, beta, gam(k), ua, ub));
        end
    end
end
end

function M = from_b(Xh, Qb)
% (b, a, c) coefficients with y in the 1D basis -> core (a, j, c) with y physical
[nb, ra, rc] = size(Xh);
Y = Qb*reshape(Xh, nb, []);
M = permute(reshape(Y, [], ra, rc), [2 1 3]);
end

function v = getopt(s, f, d)
if isfield(s, f) && ~isempty(s.(f)), v = s.(f); else, v = d; end
end
