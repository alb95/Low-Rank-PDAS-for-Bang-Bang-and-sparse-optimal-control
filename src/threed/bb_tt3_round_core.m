function T = bb_tt3_round_core(M, Ux, Uz, tol)
%BB_TT3_ROUND_CORE  TT (x | y | z) of X(i,j,k) = sum_{a,c} Ux(i,a) M(a,j,c) Uz(k,c) with Ux, Uz
%   orthonormal columns: TT-SVD of the small core M (r_x x n x r_z), relative Frobenius
%   accuracy tol. T.C1 (n x r1), T.C2 (r1 x n x r2), T.C3 (r2 x n); T.r = [r1 r2].
[rx, n, rz] = size(M); nrm = norm(M(:));
if nrm == 0
    T.C1 = zeros(size(Ux, 1), 1); T.C2 = zeros(1, n, 1); T.C3 = zeros(1, size(Uz, 1)); T.r = [1 1]; return
end
d = tol*nrm/sqrt(2);
[U, s, V] = svd(reshape(M, rx, n*rz), 'econ'); s = diag(s);
r1 = trunc(s, d); W = s(1:r1).*V(:, 1:r1)';                     % r1 x (n rz)
[U2, s2, V2] = svd(reshape(W, r1*n, rz), 'econ'); s2 = diag(s2);
r2 = trunc(s2, d);
T.C1 = Ux*U(:, 1:r1);
T.C2 = reshape(U2(:, 1:r2), r1, n, r2);
T.C3 = (s2(1:r2).*V2(:, 1:r2)')*Uz';
T.r = [r1 r2];
end

function r = trunc(s, d)
tail = sqrt(flipud(cumsum(flipud(s.^2))));
r = max(1, nnz(tail > d));
end
