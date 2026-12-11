function out = bb_pdas_full(S, yd, beta, gamma, opts)
%BB_PDAS_FULL  Full-grid reference: primal-dual active set (= semismooth Newton) for
%   min 1/2 |y - yd|^2 + beta/2 |u|^2 + gamma |u|_1   s.t.  K(y) = u,  ua <= u <= ub
%   (5-point Laplacian, Euclidean sums; the common factor h^2 does not change the solution).
%
%   Optimality: K(y) = u,  K(p) = y - yd,  u = bb_control_law(p).  Eliminating y:
%       p = K^{-2}(u) - K^{-1}(yd).
%   On fixed active sets u = c + E_I w with w = u on the thin linear set I, w = (sh - p)/beta
%   (bb_active_sets). With R := K^{-2}(c) - K^{-1}(yd), p = R + K^{-2}(E_I w), and on I
%       (beta I + [K^{-2}]_II) w = sh_I - R_I,
%   an SPD system of size |I| for the bounded values w, solved by PCG (each product = one
%   K^{-2}, i.e. two fast solves).
%   opts: ua (-1), ub (1), maxit (60), tol_pcg (1e-12), p0 (starting adjoint, default
%   -K^{-1}(yd)). With p0 = q and maxit = 1, out.p is the exact Newton (PDAS) step N(q).
if nargin < 4 || isempty(gamma), gamma = 0; end
if nargin < 5, opts = struct(); end
ua = getopt(opts, 'ua', -1); ub = getopt(opts, 'ub', 1);
maxit = getopt(opts, 'maxit', 60); tol_pcg = getopt(opts, 'tol_pcg', 1e-12);
Kyd = S.kinv(yd); p = getopt(opts, 'p0', -Kyd); prev = []; its = 0; ncg = [];
for it = 1:maxit
    [c, I, key, sh] = bb_active_sets(p, beta, gamma, ua, ub);
    if ~isempty(prev) && isequal(key, prev), break; end
    if it == maxit && maxit > 1, warning('bb_pdas_full: maxit = %d reached without convergence', maxit); end
    prev = key; its = its + 1;
    R = S.kinv2(c) - Kyd;
    if nnz(I) > 0
        afun = @(w) beta*w + restrict(S.kinv2(scatter_on(w, I)), I);
        [w, flag, ~, iters] = pcg(afun, sh(I) - R(I), tol_pcg, 3000);
        if flag ~= 0, warning('bb_pdas_full: pcg flag %d at iteration %d', flag, it); end
        p = R + S.kinv2(scatter_on(w, I));
        ncg(end+1) = iters; %#ok<AGROW>
    else
        p = R;
    end
end
u = bb_control_law(p, beta, gamma, ua, ub);
y = S.kinv(u);
out.p = p; out.u = u; out.y = y; out.its = its; out.ncg = ncg;
out.J = 0.5*sum((y(:) - yd(:)).^2) + beta/2*sum(u(:).^2) + gamma*sum(abs(u(:)));
end

function v = getopt(s, f, d)
if isfield(s, f) && ~isempty(s.(f)), v = s.(f); else, v = d; end
end

function v = scatter_on(z, I)
v = zeros(size(I)); v(I) = z;
end

function z = restrict(X, I)
z = X(I);
end
