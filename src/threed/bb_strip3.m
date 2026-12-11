function [w, Xh, iters] = bb_strip3(S, pts, rhs, beta, r_s, tol)
%BB_STRIP3  Newton correction on the thin linear set I (a surface) of the 3D problem without
%   the full grid: K^{-2} projected on the first r_s^3 sine frequencies,
%       (beta I + G_II) w = rhs   by PCG.
%   One product costs O(|I| r_s + n^2 r_s^2 + n r_s^3): per z-slice the strip points enter
%   through the rows of the sine basis Q_r (n x r_s), gathered when needed, so that only
%   the indices of the points are stored (memory O(|I|), not O(|I| r_s)); the z-direction
%   enters through Q_rs(k,:).
%   pts{k} = [i j] (strip points of z-slice k), rhs: all slices stacked.
%   Xh: sine coefficients of the correction K^{-2}(E_I w), in (b, a, c) order
%   (b = y-frequency, a = x, c = z), size r_s x r_s x r_s.
if nargin < 6, tol = 1e-10; end
n = S.n; lam = S.lam(1:r_s);
Lb = lam + lam' + reshape(lam, 1, 1, r_s);                 % (a, b, c), symmetric in a, b
D = reshape(1./Lb.^2, r_s^2, r_s);
Qz = bb_sine_basis(n, r_s);
Qr = bb_sine_basis(n, r_s);                                 % n x r_s
off = zeros(n+1, 1);
for k = 1:n, off(k+1) = off(k) + size(pts{k}, 1); end
if off(end) == 0, w = zeros(0, 1); iters = 0;
else, [w, ~, ~, iters] = pcg(@(v) beta*v + evalG(v), rhs(:), tol, 2000); end
G = applyG(w);                                            % (a, b, c)
Xh = permute(reshape(G, r_s, r_s, r_s), [2 1 3]);         % (b, a, c)

    function G = applyG(v)
        Zs = zeros(r_s^2, n);
        for k = 1:n
            vk = reshape(v(off(k)+1:off(k+1)), [], 1);
            if isempty(vk), continue; end
            S_k = sparse(pts{k}(:,1), pts{k}(:,2), vk, n, n);
            Zk = Qr'*(S_k*Qr); Zs(:, k) = Zk(:);                % (a, b) for slice k
        end
        G = (Zs*Qz).*D;                                        % (a b) x c
    end

    function z = evalG(v)
        P = applyG(v)*Qz';                                     % (a b) x k
        z = zeros(off(end), 1);
        for k = 1:n
            if off(k+1) == off(k), continue; end
            W = Qr*reshape(P(:, k), r_s, r_s);                 % n x r_s
            z(off(k)+1:off(k+1)) = sum(W(pts{k}(:,1), :).*Qr(pts{k}(:,2), :), 2);
        end
    end
end
