function [A, B, Yd] = bb_heat_target(x, t, T)
%BB_HEAT_TARGET  Space-time desired state, rank 2 in every time slice:
%   y_d(x,y,t) = 3 g(x; .3 + .4 t/T) g(y; .6) - 3 sin(pi t/T) g(x; .7) g(y; .3),
%   g(s; c) = exp(-30 (s - c)^2): a blob that moves right, and one that switches on and off.
%   A{k}, B{k}: factors of slice k (y_d(:,:,k) = A{k}*B{k}'). Yd: full n x n x nt array
%   (only if requested).
g = @(c) exp(-30*(x(:)-c).^2);
nt = numel(t); A = cell(nt, 1); B = cell(nt, 1);
for k = 1:nt
    A{k} = [3*g(.3 + .4*t(k)/T), -3*sin(pi*t(k)/T)*g(.7)];
    B{k} = [g(.6), g(.3)];
end
if nargout > 2
    n = numel(x); Yd = zeros(n, n, nt);
    for k = 1:nt, Yd(:,:,k) = A{k}*B{k}'; end
end
end
