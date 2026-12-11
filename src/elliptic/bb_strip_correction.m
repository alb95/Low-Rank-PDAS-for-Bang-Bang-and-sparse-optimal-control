function [w, Xa, Xb] = bb_strip_correction(S, li, rhs, beta, r_s)
%BB_STRIP_CORRECTION  Step (iii) in two dimensions: the Newton system on the thin inactive
%   set I, without the full grid (Section 4 of the paper, "Step (iii)").
%
%   [w, Xa, Xb] = BB_STRIP_CORRECTION(S, li, rhs, beta, r_s)
%
%   On I the control is linear in p; with w = u on I the PDAS system on I reads
%       (beta I + [K^{-2}]_{II}) w = rhs = sh_I - R_I     (see bb_pdas_full).
%   K^{-2} is replaced by its projection on the first r_s sine frequencies per direction,
%       K^{-2} ~ Q_r diag(1/(lam_a + lam_b)^2) Q_r'   (a, b <= r_s),
%   which is symmetric positive semidefinite, with error <= |Z|_F / lam_{r_s+1}^2 on any
%   input Z. With Phi(q, (a,b)) = Q(i_q, a) Q(j_q, b) (m x r_s^2) the projected matrix is
%   G = Phi diag(1/(lam_a + lam_b)^2) Phi', assembled in O(m^2 r_s^2) without the grid.
%   li: linear indices of I in the n x n grid (column-major).
%   Output: w (control on I) and the correction K^{-2}(E_I w) ~ Xa*Xb' (rank <= r_s), so
%   that p = R + Xa*Xb'.
n = S.n; m = numel(li);
[ii, jj] = ind2sub([n n], li(:));
Qi = bb_sine_basis(n, r_s, ii); Qj = bb_sine_basis(n, r_s, jj);         % m x r_s each
d = 1./(S.lam(1:r_s) + S.lam(1:r_s)').^2;                               % r_s x r_s
Phi = reshape(permute(Qi, [1 3 2]) .* Qj, m, r_s^2);                    % column b + (a-1) r_s = Qi(:,a).*Qj(:,b)
dv = reshape(d', [], 1);                                                % same ordering (b fastest)
G = (Phi .* dv') * Phi';
w = (beta*eye(m) + G) \ rhs(:);
Zh = reshape(Phi'*w, r_s, r_s)';                                        % Zh(a,b) = sum_q w_q Q(i_q,a) Q(j_q,b)
Mh = Zh .* d;
Qr = bb_sine_basis(n, r_s);
[U, s, V] = svd(Mh);
Xa = Qr*(U*s); Xb = Qr*V;
end
