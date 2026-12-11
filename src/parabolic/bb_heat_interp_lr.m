function [PA, PB] = bb_heat_interp_lr(Hc, PAc, PBc, Hf, tol)
%BB_HEAT_INTERP_LR  Interpolate a space-time function stored by time slices in factored form
%   (X(:,:,k) = PAc{k}*PBc{k}') from the grid of Hc to the grid of Hf (bb_heat_setup):
%   linear interpolation of the factor columns in space (slice ranks unchanged) and linear
%   interpolation between the two neighbouring slices in time (ranks add, then rounding to
%   tol). Used for nested iteration: the solution on a coarse grid is the initial guess on
%   the fine grid. The adjoint of the discrete problem approximates the continuous adjoint
%   pointwise (uniform weights dropped), so no rescaling is needed.
if nargin < 5, tol = 1e-8; end
ip = @(X) interp1(Hc.x, X, Hf.x, 'linear', 'extrap');
A = cellfun(ip, PAc, 'UniformOutput', false); B = cellfun(ip, PBc, 'UniformOutput', false);
tc = Hc.t; PA = cell(Hf.nt, 1); PB = cell(Hf.nt, 1);
for k = 1:Hf.nt
    t = Hf.t(k);
    if t <= tc(1), PA{k} = A{1}; PB{k} = B{1}; continue; end
    if t >= tc(end), PA{k} = A{end}; PB{k} = B{end}; continue; end
    m = find(tc <= t, 1, 'last'); th = (t - tc(m))/(tc(m+1) - tc(m));
    if th < 1e-12, PA{k} = A{m}; PB{k} = B{m}; continue; end
    [PA{k}, PB{k}] = bb_round_lr([(1 - th)*A{m}, th*A{m+1}], [B{m}, B{m+1}], tol);
end
end
