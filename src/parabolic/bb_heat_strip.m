function [w, XA, XB, iters] = bb_heat_strip(H, pts, rhs, beta, r_s, tol)
%BB_HEAT_STRIP  Newton correction on the thin linear set I of a space-time problem,
%   without the full grid. G = Phi'*Phi is projected on the first r_s x r_s sine
%   frequencies of every time slice (in time nothing is truncated), and
%       (beta I + G_II) w = rhs
%   is solved by PCG. The strip points lie on the grid, so the sine coefficients of E_I v are
%   Q_r' * (A_i * (v .* Q_r(j,:))) with a fixed sparse row-gathering matrix A_i, and the
%   evaluation at the points is sum((Q_r P)(i,:) .* Q_r(j,:), 2): a product costs
%   O(|I| r_s + nt n r_s^2) instead of O(|I| r_s^2) (no n x n object either way).
%   With convection (H.Ex) the propagator is replaced by its Galerkin projection on the
%   first r_s sine modes per direction (H.Exr, H.Eyr), an approximation.
%   pts{k} = [i j] (strip points of slice k), rhs: all slices stacked.
%   Returns w and the correction G(E_I w) in factored form per slice (XA{k}*XB{k}',
%   physical coordinates, rank <= r_s). iters: PCG iterations.
if nargin < 6, tol = 1e-10; end
n = H.n; nt = H.nt; tau = H.tau;
conv = isfield(H, 'Ex');
if conv, Exr = H.Exr(r_s); Eyr = H.Eyr(r_s); Exsr = H.Exsr(r_s); Eysr = H.Eysr(r_s);
else, er = H.e(1:r_s); Er = er*er'; sr = H.s(1:r_s); Sr = sr*sr'; end
Qr = H.brows(r_s, 1:n);                              % n x r_s
Ai = cell(nt, 1); Ii = cell(nt, 1); Qj = cell(nt, 1); off = zeros(nt+1, 1);
for k = 1:nt
    m = size(pts{k}, 1);
    Ii{k} = pts{k}(:,1); Qj{k} = Qr(pts{k}(:,2), :);
    Ai{k} = sparse(pts{k}(:,1), (1:m)', 1, n, m);
    off(k+1) = off(k) + m;
end
afun = @(v) beta*v + evalG(v);
if off(end) == 0, w = zeros(0, 1); iters = 0;
else, [w, ~, ~, iters] = pcg(afun, rhs(:), tol, 2000); end
P = applyG(w);
XA = cell(nt, 1); XB = cell(nt, 1);
for k = 1:nt
    [U, s, V] = svd(P{k}); s = diag(s); r = max(1, nnz(s > 1e-14*max(s(1), realmin)));
    XA{k} = Qr*(U(:,1:r).*s(1:r)'); XB{k} = Qr*V(:,1:r);
end

    function P = applyG(v)
        % sine coefficients of E_I v, then G slice by slice (forward, then backward)
        Y = cell(nt, 1); y = zeros(r_s);
        for kk = 1:nt
            vk = reshape(v(off(kk)+1:off(kk+1)), [], 1);
            z = tau*(Qr'*(Ai{kk}*(vk.*Qj{kk})));
            if conv, y = Exr*y*Eyr' + Exsr*z*Eysr'; else, y = Er.*y + Sr.*z; end
            Y{kk} = y;
        end
        P = cell(nt, 1); q = zeros(r_s);
        for kk = nt:-1:1
            if conv, q = Y{kk} + Exr'*q*Eyr; P{kk} = tau*(Exsr'*q*Eysr);
            else, q = Y{kk} + Er.*q; P{kk} = tau*Sr.*q; end
        end
    end

    function z = evalG(v)
        P = applyG(v); z = zeros(off(end), 1);
        for kk = 1:nt
            W = Qr*P{kk};
            z(off(kk)+1:off(kk+1)) = sum(W(Ii{kk}, :).*Qj{kk}, 2);
        end
    end
end
