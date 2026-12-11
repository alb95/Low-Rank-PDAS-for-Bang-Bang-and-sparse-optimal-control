function [H, ydA, ydB, mask, P] = bb_app_heating(n, nt, P)
%BB_APP_HEATING  Application: heat treatment of a steel plate with an array of heaters.
%   A square steel plate (side L) is heated from below by a K x K array of square heaters
%   with bounded power density 0 <= q <= q_max. The heaters must reproduce the temperature
%   field of a moving concentrated source (as in laser surface treatment): a Gaussian spot of
%   peak flux q_src and radius spot_radius moving on a circular track. The desired state is
%   the temperature that this source would produce, y_d = Phi(s) (computed on factors), so
%   it is physically consistent (diffusion and losses included); the heaters cannot
%   concentrate the power, so the optimal control saturates (bang-bang) and is sparse.
%   The plate loses heat through its faces (convection, coefficient h_air) and edges.
%   Energy is paid for: the L1 term gamma*int u is the consumed energy (u >= 0).
%   Nondimensional model (x' = x/L, t' = kappa t/L^2, y = dT/dT_ref):
%       y_t - Delta y + sigma y = chi_heaters * u,  dy/dn + Bi y = 0,  y(0) = 0,
%       sigma = 2 h_air L^2/(k d),  Bi = h_air L/k,  u = q L^2/(k d dT_ref).
%   Returns the operator (bb_heat_setup with Robin conditions), the target by time slices,
%   the heater mask {mx, my} (rank one) and the parameter struct P completed with the
%   derived quantities (sigma, Bi, T, ub, scales to convert back to physical units, spot
%   centre P.cx, P.cy at every time step, nondimensional).
%   P fields (defaults): L 0.1 m, d 0.005 m, k 45 W/(m K), kappa 1.2e-5 m^2/s (steel),
%   h_air 20 W/(m^2 K), q_max 3e5 W/m^2, t_end 60 s, K 8 heaters per side, fill 0.64
%   (heater side / pitch = 0.8), dT_ref 100 K, q_src 1e6 W/m^2 (peak flux of the source),
%   spot_radius 0.01 m, track_radius 0.025 m, laps 1.
if nargin < 3, P = struct(); end
P = setdef(P, 'L', 0.1); P = setdef(P, 'd', 0.005); P = setdef(P, 'k', 45);
P = setdef(P, 'kappa', 1.2e-5); P = setdef(P, 'h_air', 20); P = setdef(P, 'q_max', 3e5);
P = setdef(P, 't_end', 60); P = setdef(P, 'K', 8); P = setdef(P, 'fill', 0.64);
P = setdef(P, 'dT_ref', 100); P = setdef(P, 'q_src', 1e6); P = setdef(P, 'spot_radius', 0.01);
P = setdef(P, 'track_radius', 0.025); P = setdef(P, 'laps', 1);
P.sigma = 2*P.h_air*P.L^2/(P.k*P.d);
P.Bi = P.h_air*P.L/P.k;
P.T = P.kappa*P.t_end/P.L^2;
P.ub = P.q_max*P.L^2/(P.k*P.d*P.dT_ref);
P.time_scale = P.L^2/P.kappa;                       % s per unit of t'
P.power_scale = P.k*P.d*P.dT_ref/P.L^2;             % W/m^2 per unit of u
H = bb_heat_setup(n, nt, P.T, struct('type', 'robin', 'Bi', P.Bi, 'sigma', P.sigma));
% heaters: K x K squares of side sqrt(fill)/K centred in the cells of a K x K grid
w = sqrt(P.fill)/P.K; c = ((1:P.K) - 0.5)/P.K;
m1 = any(abs(H.x - c) <= w/2, 2);
mask = {double(m1), double(m1)};
% source: Gaussian spot of radius rs moving on a circle of radius rt around the centre
rs = P.spot_radius/P.L; rt = P.track_radius/P.L;
a = P.q_src/P.power_scale; sA = cell(nt, 1); sB = cell(nt, 1); P.cx = zeros(nt, 1); P.cy = zeros(nt, 1);
for kk = 1:nt
    th = 2*pi*P.laps*H.t(kk)/P.T;
    cx = 0.5 + rt*cos(th); cy = 0.5 + rt*sin(th); P.cx(kk) = cx; P.cy(kk) = cy;
    sA{kk} = H.tos(a*exp(-((H.x - cx)/rs).^2)); sB{kk} = H.tos(exp(-((H.x - cy)/rs).^2));
end
[ydA, ydB] = bb_heat_prop_lr(H, sA, sB, 'fwd', 1e-10);          % y_d = Phi(source)
ydA = cellfun(H.froms, ydA, 'UniformOutput', false); ydB = cellfun(H.froms, ydB, 'UniformOutput', false);
P.yd_rank = max(cellfun(@(X) size(X, 2), ydA));
end

function P = setdef(P, f, v)
if ~isfield(P, f) || isempty(P.(f)), P.(f) = v; end
end
