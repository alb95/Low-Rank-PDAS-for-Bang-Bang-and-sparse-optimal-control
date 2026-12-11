function out = bb_heat_pdas_full(H, yd, beta, gamma, opts)
%BB_HEAT_PDAS_FULL  Full-grid reference for space-time bang-bang / sparse control:
%   min 1/2 |y - yd|^2 + beta/2 |u|^2 + gamma |u|_1  s.t.  y = Phi(u),  ua <= u <= ub
%   (heat equation, bb_heat_setup). Same primal-dual active set method as bb_pdas_full with
%   K^{-2} replaced by G = Phi'*Phi and K^{-1}(yd) by Phi'(yd):
%       p = G(c) - Phi'(yd) + G(E_I w),   (beta I + G_II) w = sh_I - R_I   (PCG).
%   opts: ua (-1), ub (1), maxit (60), tol_pcg (1e-12), mask ([] or n x n 0/1 array: the
%   control acts only where mask = 1, the active sets are read from mask.*p), p0 (initial
%   adjoint, e.g. the solution for a larger beta or on a coarser grid).
if nargin < 4 || isempty(gamma), gamma = 0; end
if nargin < 5, opts = struct(); end
ua = getopt(opts, 'ua', -1); ub = getopt(opts, 'ub', 1);
maxit = getopt(opts, 'maxit', 60); tol_pcg = getopt(opts, 'tol_pcg', 1e-12);
mask = getopt(opts, 'mask', 1); p0 = getopt(opts, 'p0', []);
Pyd = H.phit(yd); p = -Pyd; if ~isempty(p0), p = p0; end; prev = []; its = 0; ncg = [];
for it = 1:maxit
    [c, I, key, sh] = bb_active_sets(mask.*p, beta, gamma, ua, ub);
    if ~isempty(prev) && isequal(key, prev), break; end
    prev = key; its = its + 1;
    R = H.G(c) - Pyd;
    if nnz(I) > 0
        afun = @(w) beta*w + restrict(H.G(scatter_on(w, I)), I);
        [w, ~, ~, iters] = pcg(afun, sh(I) - R(I), tol_pcg, 3000);
        p = R + H.G(scatter_on(w, I));
        ncg(end+1) = iters; %#ok<AGROW>
    else
        p = R;
    end
end
u = bb_control_law(mask.*p, beta, gamma, ua, ub);
y = H.phi(u);
out.p = p; out.u = u; out.y = y; out.its = its; out.ncg = ncg;
out.J = 0.5*sum((y(:) - yd(:)).^2) + beta/2*sum(u(:).^2) + sum(reshape(gamma.*abs(u), [], 1));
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
