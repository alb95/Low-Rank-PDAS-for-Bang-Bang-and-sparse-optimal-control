function Kr = bb_ka_galerkin(S, r)
%BB_KA_GALERKIN  Galerkin matrix of K_a (bb_varcoef_setup) on span{q_a q_b'}, a, b <= r (sine
%   vectors): Kr((a,b),(c,d)) = <q_a q_b', K_a(q_c q_d')>, an r^2 x r^2 SPD matrix, computed
%   from the low-rank factors of the coefficient (nothing of size n^2). For a = 1 it is
%   diag(lam_a + lam_b). Used by the strip correction of bb_pdas_lowrank_ka.
n = S.n; Q = bb_sine_basis(n, r); Dq = S.D*Q;
kr = @(X, Y) reshape(X .* reshape(Y, [], 1, r), size(X, 1), r*r);   % row-wise Khatri-Rao
Wx = kr(Dq, Dq); Wy = kr(Q, Q);                          % (e,(a,c)), (j,(b,d))
M1 = sum(Wx, 1)'*sum(Wy, 1) + S.kappa*(Wx'*S.PAx)*(S.PBx'*Wy);
Wq = kr(Q, Q); Wd = kr(Dq, Dq);                          % (i,(a,c)), (e,(b,d))
M2 = sum(Wq, 1)'*sum(Wd, 1) + S.kappa*(Wq'*S.PAy)*(S.PBy'*Wd);
Kr = reshape(permute(reshape(M1 + M2, r, r, r, r), [1 3 2 4]), r*r, r*r);
Kr = (Kr + Kr')/2;
end
