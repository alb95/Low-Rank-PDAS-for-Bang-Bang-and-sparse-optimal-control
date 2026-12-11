function [A, B, Yd] = bb_heat_target_pps(H)
%BB_HEAT_TARGET_PPS  Time-independent target y_d = sin(pi x1) sin(pi x2) of the heat example
%   of Pearson, Porcelli, Stoll (2020), by time slices (A{k}*B{k}') and, if requested, full.
s = sin(pi*H.x); A = repmat({s}, H.nt, 1); B = A;
if nargout > 2, Yd = repmat(s*s', 1, 1, H.nt); end
end
