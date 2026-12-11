function [H, F, mask, P] = bb_app_heating3(n, nt, P, full_grid)
%BB_APP_HEATING3  Application in 3D + time: a steel cube (side L) heated by a K x K array of
%   heaters in a layer under its top face (0 <= q <= q_max, volumetric), which must reproduce
%   the temperature field of a moving laser-like source deposited just under the top face
%   (Gaussian spot of radius spot_radius, depth spot_depth, moving on a circle of radius
%   track_radius). Heat losses to air through all faces (Robin, Bi = h_air L / k).
%   Energy is paid for (L1 term, u >= 0). Target y_d = Phi(source) (the solver takes the
%   source and forms Phi'(y_d) = G(source) exactly: opts.source = true).
%   Nondimensional: x' = x/L, t' = kappa t/L^2, u = q_v L^2/(k dT_ref) (q_v in W/m^3).
%   Returns the operator (bb_heat3_setup, Robin), the source by time slices in CP form
%   F{k} = {Fx, Fy, Fz}, the heater mask {mx, my, mz} and the parameters completed with the
%   derived quantities (Bi, T, ub, scales, spot centre cx, cy).
%   P fields (defaults): L 0.05 m, k 45 W/(m K), kappa 1.2e-5 m^2/s, h_air 20 W/(m^2 K),
%   t_end 30 s, K 8 heaters per side, fill 0.64, layer 0.15 (heater layer thickness / L),
%   q_max 3e5 W/m^2 (per unit heater area, spread over the layer), q_src 1e6 W/m^2 (peak of
%   the source, spread over spot_depth), spot_radius 0.005 m, spot_depth 0.0025 m,
%   track_radius 0.0125 m, dT_ref 100 K.
if nargin < 3, P = struct(); end
if nargin < 4, full_grid = false; end
d = struct('L', 0.05, 'k', 45, 'kappa', 1.2e-5, 'h_air', 20, 't_end', 30, 'K', 8, ...
    'fill', 0.64, 'layer', 0.15, 'q_max', 3e5, 'q_src', 1e6, 'spot_radius', 0.005, ...
    'spot_depth', 0.0025, 'track_radius', 0.0125, 'dT_ref', 100);
for f = fieldnames(d)', if ~isfield(P, f{1}) || isempty(P.(f{1})), P.(f{1}) = d.(f{1}); end, end
P.Bi = P.h_air*P.L/P.k; P.T = P.kappa*P.t_end/P.L^2;
P.time_scale = P.L^2/P.kappa; P.power_scale = P.k*P.dT_ref/P.L^2;     % W/m^3 per unit of u
P.ub = (P.q_max/(P.layer*P.L))/P.power_scale;
H = bb_heat3_setup(n, nt, P.T, full_grid, struct('type', 'robin', 'Bi', P.Bi));
w = sqrt(P.fill)/P.K; c = ((1:P.K) - 0.5)/P.K;
m1 = double(any(abs(H.x - c) <= w/2, 2));
mask = {m1, m1, double(H.x >= 1 - P.layer)};
a = (P.q_src/P.spot_depth)/P.power_scale; rs = P.spot_radius/P.L; rt = P.track_radius/P.L;
zd = P.spot_depth/P.L; gz = exp(-((H.x - (1 - zd))/zd).^2);
F = cell(nt, 1); P.cx = zeros(nt, 1); P.cy = zeros(nt, 1);
for kk = 1:nt
    th = 2*pi*H.t(kk)/P.T; cx = .5 + rt*cos(th); cy = .5 + rt*sin(th); P.cx(kk) = cx; P.cy(kk) = cy;
    F{kk} = {a*exp(-((H.x - cx)/rs).^2), exp(-((H.x - cy)/rs).^2), gz};
end
end
