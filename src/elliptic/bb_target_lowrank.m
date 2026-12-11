function [A, B] = bb_target_lowrank(x)
%BB_TARGET_LOWRANK  Desired state y_d = A*B' of exact rank 2 (two separable Gaussians):
%   y_d(x,y) = 3 g(x;.35) g(y;.6) - 3 g(x;.7) g(y;.3),   g(t;c) = exp(-30 (t-c)^2).
g = @(c) exp(-30*(x(:)-c).^2);
A = [3*g(.35), -3*g(.7)];
B = [g(.6), g(.3)];
end
