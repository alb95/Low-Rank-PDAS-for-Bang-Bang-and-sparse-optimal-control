function [U, V] = bb_ka_apply(S, A, B)
%BB_KA_APPLY  K_a(A*B') = U*V' for the variable coefficient of bb_varcoef_setup, exactly, on
%   the factors (no rounding): with Ax = 1 + kappa*PAx*PBx',
%   Dx'*(Ax .* ((D*A)*B')) = D'*[D*A, kappa*(PAx(:,l).*(D*A))] * [B, PBx(:,l).*B]'   and
%   (Ay .* (A*(D*B)'))*D   = [A, kappa*(PAy(:,l).*A)] * (D'*[D*B, PBy(:,l).*(D*B)])'.
D = S.D; k = S.kappa; DA = D*A; DB = D*B;
s1 = size(S.PAx, 2); s2 = size(S.PAy, 2); r = size(A, 2);
U1 = zeros(size(DA, 1), r*(1+s1)); V1 = zeros(size(B, 1), r*(1+s1));
U1(:, 1:r) = DA; V1(:, 1:r) = B;
for l = 1:s1
    U1(:, l*r+(1:r)) = k*S.PAx(:, l).*DA; V1(:, l*r+(1:r)) = S.PBx(:, l).*B;
end
U2 = zeros(size(A, 1), r*(1+s2)); V2 = zeros(size(DB, 1), r*(1+s2));
U2(:, 1:r) = A; V2(:, 1:r) = DB;
for l = 1:s2
    U2(:, l*r+(1:r)) = k*S.PAy(:, l).*A; V2(:, l*r+(1:r)) = S.PBy(:, l).*DB;
end
U = [D'*U1, U2]; V = [V1, D'*V2];
end
