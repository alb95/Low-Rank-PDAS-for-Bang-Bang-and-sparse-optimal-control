function [r, sv] = bb_slices_tt_ranks(A, B, tol)
%BB_SLICES_TT_RANKS  TT ranks (x | y | t) of a space-time function stored by time slices,
%   X(:,:,k) = A{k}*B{k}', without forming X. The TT ranks are the ranks of the unfoldings
%   X_(1) = [X_1, ..., X_nt] (n x n*nt) and X_(12) = [vec X_1, ..., vec X_nt] (n^2 x nt):
%     X_(1)  = [A_1 ... A_nt] * blkdiag(B_k)'  ->  QR of both factors, SVD of a small core;
%     X_(12) via its nt x nt Gram matrix, Gram(k,l) = sum((A_k'A_l).*(B_k'B_l))
%            (singular values below ~1e-8*sigma_1 are not resolved: use tol >= 1e-7).
%   r = [r1, r2] (relative tolerance tol on the singular values, as bb_erank);
%   sv = {singular values of X_(1), of X_(12)}.
nt = numel(A); rk = cellfun(@(X) size(X, 2), A(:)); R = sum(rk);
[~, Ra] = qr([A{:}], 0);
Rb = zeros(R, R); o = 0;
for k = 1:nt
    [~, Rk] = qr(B{k}, 0); Rb(o+(1:rk(k)), o+(1:size(Rk,1))) = Rk'; o = o + rk(k);
end
s1 = svd(Ra*Rb);
Aall = [A{:}]; Ball = [B{:}];
Ind = zeros(R, nt); o = 0;
for k = 1:nt, Ind(o+(1:rk(k)), k) = 1; o = o + rk(k); end
Gm = Ind'*((Aall'*Aall).*(Ball'*Ball))*Ind; Gm = (Gm + Gm')/2;
s2 = sqrt(max(sort(eig(Gm), 'descend'), 0));
r = [nnz(s1 > tol*s1(1)), nnz(s2 > tol*s2(1))]; sv = {s1, s2};
end
