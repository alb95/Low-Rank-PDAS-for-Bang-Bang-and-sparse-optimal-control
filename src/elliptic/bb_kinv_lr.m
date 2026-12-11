function [A2, B2] = bb_kinv_lr(S, A, B, tol, rmax)
%BB_KINV_LR  K^{-1}(A*B') in factored form: exponential sum (bb_lr_setup) + rounding.
%   No n x n matrix is formed: the DST is applied to the n x r factors (bb_sine_tr).
if nargin < 4 || isempty(tol), tol = 1e-10; end
if nargin < 5, rmax = []; end
[n, m] = size(S.E); r = size(A, 2);
Ae = bb_sine_tr(A); Be = bb_sine_tr(B);
FA = reshape(S.E .* permute(Ae, [1 3 2]), n, m*r);
FB = reshape(S.E .* permute(Be, [1 3 2]), n, m*r);
[A2, B2] = bb_round_lr(FA, FB, tol, rmax);
A2 = bb_sine_tr(A2); B2 = bb_sine_tr(B2);
end
