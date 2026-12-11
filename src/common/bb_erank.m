function r = bb_erank(M, tol)
%BB_ERANK  Number of singular values larger than tol*sigma_1.
s = svd(M);
r = nnz(s > tol*s(1));
end
