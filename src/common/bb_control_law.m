function u = bb_control_law(p, beta, gamma, ua, ub)
%BB_CONTROL_LAW  Optimal control as a pointwise function of the adjoint:
%   u = clip( -shrink(p, gamma) / beta, ua, ub ),  shrink(p,g) = sign(p) max(|p| - g, 0).
%   gamma = 0: box constraints only (bang-bang for small beta).
if nargin < 3 || isempty(gamma), gamma = 0; end
if nargin < 4 || isempty(ua), ua = -1; end
if nargin < 5 || isempty(ub), ub = 1; end
sh = sign(p).*max(abs(p) - gamma, 0);
u = min(max(-sh/beta, ua), ub);
end
