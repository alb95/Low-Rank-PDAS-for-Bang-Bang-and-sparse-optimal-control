function X = bb_tt3_full(T)
%BB_TT3_FULL  Full n1 x n2 x n3 array of a TT x | y | z (small cases only).
[r1, n2, r2] = size(T.C2); n1 = size(T.C1, 1); n3 = size(T.C3, 2);
X = reshape(T.C1*reshape(reshape(T.C2, r1*n2, r2)*T.C3, r1, n2*n3), n1, n2, n3);
end
