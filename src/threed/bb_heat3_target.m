function [F, Yd] = bb_heat3_target(x, t, T)
%BB_HEAT3_TARGET  3D + time desired state, CP rank 2 in every time slice:
%   y_d = 3 g(x; .3 + .4 t/T) g(y; .6) g(z; .5) - 3 sin(pi t/T) g(x; .7) g(y; .3) g(z; .4),
%   g(s; c) = exp(-30 (s - c)^2): a blob that moves along x, and one that switches on and off.
%   F{k} = {Fx, Fy, Fz} (n x 2 factors of slice k). Yd: full n x n x n x nt (if requested).
g = @(c) exp(-30*(x(:) - c).^2);
nt = numel(t); F = cell(nt, 1);
for k = 1:nt
    F{k} = {[3*g(.3 + .4*t(k)/T), -3*sin(pi*t(k)/T)*g(.7)], [g(.6), g(.3)], [g(.5), g(.4)]};
end
if nargout > 1
    n = numel(x); Yd = zeros(n, n, n, nt);
    for k = 1:nt
        for r = 1:2
            Yd(:,:,:,k) = Yd(:,:,:,k) + F{k}{1}(:,r) .* F{k}{2}(:,r)' .* reshape(F{k}{3}(:,r), 1, 1, n);
        end
    end
end
end
