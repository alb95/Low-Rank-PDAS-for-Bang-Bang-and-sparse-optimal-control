function out = bb_heat_sweep(H, PA, PB, ydA, ydB, beta, gamma, ua, ub, mask, ks, probe)
%BB_HEAT_SWEEP  Forward sweep from a low-rank adjoint: control u = bb_control_law(mask.*p)
%   slice by slice, state y = Phi(chi u) by exact time stepping, keeping only the current
%   slice in memory (O(n^2) memory, no n x n x nt array). Returns the cost
%   J = 1/2|y - yd|^2 + beta/2|u|^2 + gamma|u|_1, per-step diagnostics and snapshots.
%   The state is kept in spectral coordinates (one 2D transform per step, of u).
%   mask = {mx, my}; ks: slices to store (u and y); probe(k, :) = [i j]: grid point where
%   y and yd are recorded at step k (e.g. the centre of the moving spot).
%   out: J, u_sum(k) (sum of u over the grid), u_on(k) (fraction of the heater area at
%   ub), y_probe(k), yd_probe(k), U{.}, Y{.} (snapshots at ks).
n = H.n; nt = H.nt; M = mask{1}(:)*mask{2}(:)'; Ed = H.e*H.e'; Sd = H.s*H.s';
if nargin < 11, ks = []; end
if nargin < 12, probe = []; end
J = 0; yh = zeros(n); out.U = {}; out.Y = {};
out.u_sum = zeros(nt, 1); out.u_on = zeros(nt, 1); out.y_probe = nan(nt, 1); out.yd_probe = nan(nt, 1);
area = nnz(M);
for k = 1:nt
    u = bb_control_law(M.*(PA{k}*PB{k}'), beta, gamma, ua, ub);
    yh = Ed.*yh + H.tau*Sd.*tr2(H.tos, u);                  % y_k = E y_{k-1} + tau S u_k, spectral
    ydh = H.tos(ydA{k})*H.tos(ydB{k})';                     % y_d in spectral coordinates
    J = J + 0.5*sum((yh(:) - ydh(:)).^2) + beta/2*sum(u(:).^2) + gamma*sum(abs(u(:)));  % Parseval
    out.u_sum(k) = sum(u(:)); out.u_on(k) = nnz(u == ub)/area;
    if ~isempty(probe)
        ij = probe(k, :); vi = H.brows(n, ij(1)); vj = H.brows(n, ij(2));
        out.y_probe(k) = vi*yh*vj'; out.yd_probe(k) = ydA{k}(ij(1), :)*ydB{k}(ij(2), :)';
    end
    q = find(ks == k, 1);
    if ~isempty(q), out.U{q} = u; out.Y{q} = tr2(H.froms, yh); end
end
out.J = J;
end

function X = tr2(f, X)
X = f(f(X).').';
end
