function [F, Yd] = bb_target3(x)
%BB_TARGET3  3D desired state, CP rank 2 (two separable Gaussians):
%   y_d = 3 g(x;.35) g(y;.6) g(z;.5) - 3 g(x;.7) g(y;.3) g(z;.4),  g(s;c) = exp(-30 (s-c)^2).
%   F = {Fx, Fy, Fz}, n x 2 factors (y_d = sum_r Fx(:,r) o Fy(:,r) o Fz(:,r)).
%   Yd: full n x n x n array (only if requested).
g = @(c) exp(-30*(x(:)-c).^2);
F = {[3*g(.35), -3*g(.7)], [g(.6), g(.3)], [g(.5), g(.4)]};
if nargout > 1
    n = numel(x); Yd = zeros(n, n, n);
    for r = 1:2
        Yd = Yd + F{1}(:,r) .* F{2}(:,r)' .* reshape(F{3}(:,r), 1, 1, n);
    end
end
end
