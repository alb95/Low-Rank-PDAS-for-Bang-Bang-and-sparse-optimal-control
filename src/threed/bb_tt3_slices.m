function [A, B] = bb_tt3_slices(T, ks)
%BB_TT3_SLICES  z-slices of a TT (x | y | z) in factored form: X(:,:,k) = A*B{k}'.
%   A = T.C1 (n x r1) is shared by all slices, B{k} = (C2 contracted with C3(:,k))'.
%   ks: slice indices (default all).
[r1, n, r2] = size(T.C2);
if nargin < 2, ks = 1:size(T.C3, 2); end
A = T.C1; P = reshape(T.C2, r1*n, r2)*T.C3(:, ks); B = cell(numel(ks), 1);
for q = 1:numel(ks), B{q} = reshape(P(:, q), r1, n)'; end
end
