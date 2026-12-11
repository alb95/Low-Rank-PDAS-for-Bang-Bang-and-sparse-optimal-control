function [w, Xh, iters] = bb_heat3_strip(H, pts, rhs, beta, r_s, tol, r_sz)
%BB_HEAT3_STRIP  Newton correction on the thin linear set of the 3D + time problem, without
%   the full grid: G = Phi'*Phi projected on the first r_s^3 sine frequencies of every time
%   slice (nothing truncated in time), (beta I + G_II) w = rhs by PCG.
%   pts{k} = [i j z] (strip points of time slice k, grouped by z-plane), rhs stacked.
%   One product costs O(|I| r_s^3), one BLAS product per time slice (row-wise Khatri-Rao
%   products of the basis rows, formed on the fly).
%   Xh{k}: sine coefficients of the correction G(E_I w) at time slice k, (b, a, c) order
%   (b = y, a = x, c = z frequency), r_s x r_s x r_sz (r_sz: frequencies in z, default r_s;
%   the z basis is H.browsz).
if nargin < 6 || isempty(tol), tol = 1e-10; end
if nargin < 7 || isempty(r_sz), r_sz = r_s; end
n = H.n; nt = H.nt; tau = H.tau; lam = H.lam(1:r_s); nz = H.nz; lamz = H.lamz(1:r_sz);
Er = exp(-tau*(lam + lam' + reshape(lamz, 1, 1, r_sz)));    % (a, b, c)
Sr = exp(-H.sfac*tau*(lam + lam' + reshape(lamz, 1, 1, r_sz)));
Q = H.brows(r_s, 1:n); Qz = H.browsz(r_sz, 1:nz);
off = zeros(nt+1, 1); zoff = cell(nt, 1);
for k = 1:nt
    m = size(pts{k}, 1); off(k+1) = off(k) + m;
    zoff{k} = [0; cumsum(accumarray(pts{k}(:,3), 1, [nz 1]))];   % points of plane z: zoff(z)+1:zoff(z+1)
end
if off(end) == 0, w = zeros(0, 1); iters = 0;
else, [w, ~, ~, iters] = pcg(@(v) beta*v + evalG(v), rhs(:), tol, 2000); end
P = applyG(w); Xh = cell(nt, 1);
for k = 1:nt, Xh{k} = permute(P{k}, [2 1 3]); end

    function P = applyG(v)
        % one BLAS product per time slice: Z(a,(b,c)) = (Q(i,:).*v)' * (Q(j,:) (*) Q(z,:))
        Z = cell(nt, 1);
        for k = 1:nt
            pk = pts{k}; vk = v(off(k)+1:off(k+1));
            if isempty(pk), Z{k} = zeros(r_s, r_s, r_sz); continue; end
            Z{k} = reshape((Q(pk(:,1), :).*vk)'*kr(Q(pk(:,2), :), Qz(pk(:,3), :)), r_s, r_s, r_sz);
        end
        y = zeros(r_s, r_s, r_sz);
        for k = 1:nt, y = Er.*y + tau*Sr.*Z{k}; Z{k} = y; end
        P = cell(nt, 1); q = zeros(r_s, r_s, r_sz);
        for k = nt:-1:1, q = Z{k} + Er.*q; P{k} = tau*Sr.*q; end
    end

    function out = evalG(v)
        P = applyG(v); out = zeros(off(end), 1);
        for k = 1:nt
            pk = pts{k};
            if isempty(pk), continue; end
            out(off(k)+1:off(k+1)) = sum((Q(pk(:,1), :)*reshape(P{k}, r_s, r_s*r_sz)).*kr(Q(pk(:,2), :), Qz(pk(:,3), :)), 2);
        end
    end
end

function C = kr(A, B)
% row-wise Khatri-Rao product: C(p, b + (c-1) ra) = A(p, b) B(p, c)
ra = size(A, 2); rb = size(B, 2); C = reshape(A .* reshape(B, [], 1, rb), size(A, 1), ra*rb);
end
