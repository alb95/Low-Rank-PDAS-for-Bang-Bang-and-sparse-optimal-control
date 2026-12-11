function P = bb_slices_full(A, B)
%BB_SLICES_FULL  Full n x n x nt array from time slices in factored form (small cases only).
n = size(A{1}, 1); P = zeros(n, n, numel(A));
for k = 1:numel(A), P(:,:,k) = A{k}*B{k}'; end
end
