function TP = bb_tt3_interp(Hc, TPc, Hf)
%BB_TT3_INTERP  Interpolate a 3D + time function stored as TT slices (bb_heat3_pdas_lowrank)
%   from the grid of Hc to the grid of Hf: linear interpolation of the TT cores in every
%   space mode (ranks unchanged) and the nearest slice in time. Initial guess for nested
%   iteration (accuracy is not needed, only a good starting point for Newton).
ip = @(X) interp1(Hc.x, X, Hf.x, 'linear', 'extrap');
if isfield(Hc, 'z'), zc = Hc.z; zf = Hf.z; else, zc = Hc.x; zf = Hf.x; end
ipz = @(X) interp1(zc, X, zf, 'linear', 'extrap');
TP = cell(Hf.nt, 1);
for k = 1:Hf.nt
    [~, m] = min(abs(Hc.t - Hf.t(k))); T = TPc{m};
    [r1, ~, r2] = size(T.C2);
    C2 = permute(T.C2, [2 1 3]); C2 = reshape(ip(reshape(C2, size(C2, 1), [])), [], r1, r2);
    TP{k} = struct('C1', ip(T.C1), 'C2', permute(C2, [2 1 3]), 'C3', ipz(T.C3')', 'r', T.r);
end
end
