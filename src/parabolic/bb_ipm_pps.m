function out = bb_ipm_pps(n, nt, T, alpha, beta, ua, ub, opts)
%BB_IPM_PPS  Interior-point method of Pearson, Porcelli and Stoll for the heat-equation
%   benchmark (Numer. Linear Algebra Appl. 27 (2020) e2276, Sections 2-4 and 5.3):
%       min 1/2 |y - y_d|^2 + alpha/2 |u|^2 + beta |u|_1,   y_t - Delta y = u,
%       Omega = (0,1)^2, y(0) = 0, y = 0 on the boundary, ua <= u <= ub,
%       y_d = sin(pi x1) sin(pi x2).
%   This is our implementation of the method described in that paper, used as a full-space
%   competitor of the low-rank PDAS. Notation of that paper: alpha is the
%   Tikhonov weight and beta the L1 weight (beta and gamma in the rest of this folder).
%
%   Discretization, as in the paper: Q1 finite elements on the uniform grid with n interior
%   nodes per direction (h = 1/(n+1)), implicit Euler with nt steps (tau = T/nt),
%   all-at-once. M, K: mass and stiffness matrices, D: lumped mass matrix (L1 term by nodal
%   quadrature), cost by the rectangle rule in time. State equation, with LL the block
%   bidiagonal matrix (diagonal M + tau K, subdiagonal -M):  LL y - tau M (w - v) = 0.
%   Smoothed reformulation (Section 2): u = w - v, 0 <= w <= max(ub,0), 0 <= v <= -min(ua,0),
%   |u| replaced by w + v.
%   Interior-point method (Section 3, Algorithm A.1): infeasible primal-dual path following,
%   mu <- sigma*mu at every iteration, steps to the boundary scaled by 0.995, stop when the
%   norms of the primal, dual and complementarity residuals are below tol_ipm.
%   Newton systems (3.2)/(4.15) by GMRES with the block triangular preconditioner P_T
%   (Section 4), applied from the right so that the stopping test is on the unpreconditioned
%   residual (relative tolerance tol_lin):
%     (1,1) block tau*M: Chebyshev semi-iteration (20 steps);
%     control block: mass matrices replaced by their diagonals, exact 2x2 inverse per node;
%     Schur complement: matching strategy, S = (LL + Mh) (tau M)^{-1} (LL + Mh)',
%       Mh diagonal (formula of Section 4.2).
%   Difference from the paper: the blocks M + tau K + Mh_k of LL + Mh are solved exactly, by
%   one sparse Cholesky factorization per time step and per interior-point iteration,
%   instead of 3 AMG V-cycles (HSL_MI20). This can only reduce the GMRES iteration counts.
%   The starting point is not specified in the paper: here w and v at the midpoints of
%   their intervals, y = 0, p = 0, mu0 = 1.
%
%   Accuracy. The stopping test of the paper is absolute, while the cost is scaled by
%   tau*h^2, and so are the multipliers: when the test is met (mu = 1.5e-8 after 13
%   iterations) the control can still be far from the bounds it should attain. To compare
%   solvers at the same accuracy we also monitor
%       kkt = |u - proj(shrink(u - c.*g, c*beta*tau*D))| / |u|,
%   the relative residual of the optimality condition of the original nonsmooth problem
%   (g: gradient of the smooth part of the reduced cost, c = 1./(alpha*tau*diag(M))), which
%   does not involve the interior-point multipliers. With opts.tol_kkt the iteration
%   continues until kkt <= tol_kkt.
%
%   opts: sigma (0.25), mu0 (1), tol_ipm (1e-6), tol_kkt ([]: stop with the test of the
%         paper), tol_lin (1e-10), maxit (60), maxit_lin (200), cheb (20), verbose (false).
%   out:  u, y, p (n x n x nt), its (interior-point iterations), its_paper (iterations at
%         which the test of the paper is first met, NaN if never), lin (GMRES iterations
%         per interior-point iteration), hist (per iteration: mu, GMRES iterations, the
%         three residuals, kkt, cumulative seconds), res, kkt, J (discrete cost), mem
%         (numbers stored at the peak, estimate: GMRES basis, iterates and Cholesky
%         factors), t (seconds: [total, factorizations, gmres]).
if nargin < 8, opts = struct(); end
sigma = getopt(opts, 'sigma', 0.25); mu = getopt(opts, 'mu0', 1);
tol_ipm = getopt(opts, 'tol_ipm', 1e-6); tol_lin = getopt(opts, 'tol_lin', 1e-10);
tol_kkt = getopt(opts, 'tol_kkt', []);
maxit = getopt(opts, 'maxit', 60); maxit_lin = getopt(opts, 'maxit_lin', 200);
ncheb = getopt(opts, 'cheb', 20); verbose = getopt(opts, 'verbose', false);
assert(ua < 0 && ub > 0, 'bb_ipm_pps: ua < 0 < ub is assumed');
t_all = tic; t_fact = 0; t_lin = 0;

% --- discretization
h = 1/(n+1); x = (1:n)'*h; e = ones(n, 1); tau = T/nt; Ns = n^2;
M1 = spdiags([e 4*e e]*(h/6), -1:1, n, n); K1 = spdiags([-e 2*e -e]/h, -1:1, n, n);
M = kron(M1, M1); K = kron(K1, M1) + kron(M1, K1); A0 = M + tau*K;
dM = full(diag(M)); dL = h^2*ones(Ns, 1);                 % diag(M) and lumped mass
Yd = repmat(kron(sin(pi*x), sin(pi*x)), 1, nt);           % Ns x nt, columns = time steps
Lop  = @(Y) A0*Y - [zeros(Ns, 1), M*Y(:, 1:end-1)];       % LL*y
Ltop = @(P) A0*P - [M*P(:, 2:end), zeros(Ns, 1)];         % LL'*p
wb = max(ub, 0); vb = -min(ua, 0);                        % 0 <= w <= wb, 0 <= v <= vb

% --- starting point
y = zeros(Ns, nt); p = zeros(Ns, nt); w = wb/2*ones(Ns, nt); v = vb/2*ones(Ns, nt);
lwa = mu./w; lwb = mu./(wb - w); lva = mu./v; lvb = mu./(vb - v);
N = Ns*nt; pack = @(a, b, c, d) [a(:); b(:); c(:); d(:)];
lin = zeros(0, 1); res = [Inf Inf Inf]; nnzR = 0; its = 0; its_paper = NaN; hist = zeros(0, 7);
cg = 1./(alpha*tau*dM); thr = cg.*(beta*tau*dL);          % for the residual kkt

for it = 1:maxit
    mu = sigma*mu; its = it;
    thw = lwa./w + lwb./(wb - w); thv = lva./v + lvb./(vb - v);
    % right-hand side of (3.2)/(4.15)
    Mu = M*(w - v); Mp = M*p;
    ry = -(tau*(M*(y - Yd)) + Ltop(p));
    rw = -( alpha*tau*Mu + beta*tau*dL - tau*Mp - mu./w + mu./(wb - w));
    rv = -(-alpha*tau*Mu + beta*tau*dL + tau*Mp - mu./v + mu./(vb - v));
    rp = -(Lop(y) - tau*Mu);
    % preconditioner: 2x2 control block with diag(M), matching strategy for the Schur complement
    a = alpha*tau*dM; dt = a.*(thw + thv) + thw.*thv;
    mh = sqrt(tau^2*dM.^2./(a + 1./(1./thw + 1./thv))).*sqrt(tau*dM);
    tf = tic; R = cell(nt, 1); q = cell(nt, 1); nnzR = 0;
    for k = 1:nt
        [R{k}, flag, q{k}] = chol(A0 + spdiags(mh(:, k), 0, Ns, Ns), 'vector');
        assert(flag == 0, 'bb_ipm_pps: Cholesky factorization failed');
        nnzR = nnzR + nnz(R{k});
    end
    t_fact = t_fact + toc(tf);
    Pinv = @(r) prec(r, Ns, nt, tau, M, dM, a, thw, thv, dt, R, q, Lop, ncheb);
    Amul = @(s) kkt_mul(s, Ns, nt, tau, alpha, M, thw, thv, Lop, Ltop);
    tl = tic;
    [s, iter, relres] = gmres_right(@(r) Amul(Pinv(r)), pack(ry, rw, rv, rp), tol_lin, maxit_lin);
    t_lin = t_lin + toc(tl);
    if relres > tol_lin, warning('bb_ipm_pps:gmres', 'GMRES stopped at %.1e (interior-point iteration %d)', relres, it); end
    lin(end+1, 1) = iter; %#ok<AGROW>
    s = reshape(Pinv(s), Ns, nt, 4); dy = s(:,:,1); dw = s(:,:,2); dv = s(:,:,3); dp = s(:,:,4);
    % multiplier steps (3.3)-(3.6)
    dlwa = -lwa.*dw./w - lwa + mu./w;  dlwb = lwb.*dw./(wb - w) - lwb + mu./(wb - w);
    dlva = -lva.*dv./v - lva + mu./v;  dlvb = lvb.*dv./(vb - v) - lvb + mu./(vb - v);
    % steps to the boundary, scaled by 0.995
    aP = min(1, 0.995*min([maxstep(w, dw, 0, wb), maxstep(v, dv, 0, vb)]));
    aD = min(1, 0.995*min([maxstep(lwa, dlwa, 0, Inf), maxstep(lwb, dlwb, 0, Inf), ...
                           maxstep(lva, dlva, 0, Inf), maxstep(lvb, dlvb, 0, Inf)]));
    y = y + aP*dy; w = w + aP*dw; v = v + aP*dv; p = p + aD*dp;
    lwa = lwa + aD*dlwa; lwb = lwb + aD*dlwb; lva = lva + aD*dlva; lvb = lvb + aD*dlvb;
    % residuals (3.7)-(3.8)
    Mu = M*(w - v); Mp = M*p;
    xp = Lop(y) - tau*Mu;
    xd = pack(tau*(M*(y - Yd)) + Ltop(p), ...
               alpha*tau*Mu + beta*tau*dL - tau*Mp - lwa + lwb, ...
              -alpha*tau*Mu + beta*tau*dL + tau*Mp - lva + lvb, []);
    xc = pack(w.*lwa - mu, (wb - w).*lwb - mu, v.*lva - mu, (vb - v).*lvb - mu);
    res = [norm(xp(:)), norm(xd), norm(xc)];
    u = w - v; z = u - cg.*(alpha*tau*Mu - tau*Mp);
    kkt = norm(reshape(u - min(max(sign(z).*max(abs(z) - thr, 0), ua), ub), [], 1))/max(norm(u(:)), realmin);
    hist(end+1, :) = [mu, lin(end), res, kkt, toc(t_all)]; %#ok<AGROW>
    if verbose
        fprintf('    ipm %2d: mu %.1e | gmres %3d | steps %.3f %.3f | res %.1e %.1e %.1e | kkt %.1e\n', it, mu, lin(end), aP, aD, res, kkt);
    end
    if isnan(its_paper) && all(res <= tol_ipm), its_paper = it; end
    if isempty(tol_kkt), if all(res <= tol_ipm), break; end
    elseif kkt <= tol_kkt, break; end
end

out.its = its; out.its_paper = its_paper; out.lin = lin; out.hist = hist; out.res = res; out.mu = mu; out.kkt = kkt;
out.J = tau/2*sum(sum((y - Yd).*(M*(y - Yd)))) + alpha*tau/2*sum(sum(u.*(M*u))) + beta*tau*sum(dL'*abs(u));
out.mem = (max(lin) + 1)*4*N + 16*N + nnzR;
out.u = reshape(u, n, n, nt); out.y = reshape(y, n, n, nt); out.p = reshape(p, n, n, nt);
out.t = [toc(t_all), t_fact, t_lin];
end

function s = kkt_mul(s, Ns, nt, tau, alpha, M, thw, thv, Lop, Ltop)
% the matrix of (4.15) without state constraints
s = reshape(s, Ns, nt, 4); dy = s(:,:,1); dw = s(:,:,2); dv = s(:,:,3); dp = s(:,:,4);
Mdu = M*(dw - dv); Mdp = M*dp;
s = [reshape(tau*(M*dy) + Ltop(dp), [], 1); reshape(alpha*tau*Mdu + thw.*dw - tau*Mdp, [], 1); ...
     reshape(-alpha*tau*Mdu + thv.*dv + tau*Mdp, [], 1); reshape(Lop(dy) - tau*Mdu, [], 1)];
end

function s = prec(r, Ns, nt, tau, M, dM, a, thw, thv, dt, R, q, Lop, ncheb)
% inverse of the block triangular preconditioner P_T
r = reshape(r, Ns, nt, 4); ry = r(:,:,1); rw = r(:,:,2); rv = r(:,:,3); rp = r(:,:,4);
xy = cheb_mass(M, dM, ry, ncheb)/tau;
xw = ((a + thv).*rw + a.*rv)./dt; xv = (a.*rw + (a + thw).*rv)./dt;
b = Lop(xy) - tau*(M*(xw - xv)) - rp;
% S^{-1} b = (LL + Mh)^{-T} (tau M) (LL + Mh)^{-1} b
z = zeros(Ns, nt); zk = zeros(Ns, 1);
for k = 1:nt, zk = csolve(R{k}, q{k}, b(:, k) + M*zk); z(:, k) = zk; end
z = tau*(M*z); xp = zeros(Ns, nt); zk = zeros(Ns, 1);
for k = nt:-1:1, zk = csolve(R{k}, q{k}, z(:, k) + M*zk); xp(:, k) = zk; end
s = [xy(:); xw(:); xv(:); xp(:)];
end

function [x, j, relres] = gmres_right(afun, b, tol, maxit)
% full GMRES for afun(x) = b, zero starting guess, stopped on the relative residual
% (the operator already contains the right preconditioner). The Krylov basis grows with
% the iteration, so that the memory is that of the iterations actually made.
n = numel(b); nb = norm(b); x = zeros(n, 1); j = 0; relres = 0;
if nb == 0, return; end
V = zeros(n, 16); V(:, 1) = b/nb; H = zeros(maxit+1, maxit); g = zeros(maxit+1, 1); g(1) = nb;
cs = zeros(maxit, 1); sn = zeros(maxit, 1);
for j = 1:maxit
    w = afun(V(:, j));
    hh = V(:, 1:j)'*w; w = w - V(:, 1:j)*hh;            % Gram-Schmidt, twice
    h2 = V(:, 1:j)'*w; w = w - V(:, 1:j)*h2; hh = hh + h2;
    H(1:j, j) = hh; H(j+1, j) = norm(w);
    for i = 1:j-1                                        % previous Givens rotations
        t = cs(i)*H(i, j) + sn(i)*H(i+1, j); H(i+1, j) = -sn(i)*H(i, j) + cs(i)*H(i+1, j); H(i, j) = t;
    end
    r = hypot(H(j, j), H(j+1, j)); cs(j) = H(j, j)/r; sn(j) = H(j+1, j)/r;
    H(j, j) = r; H(j+1, j) = 0; g(j+1) = -sn(j)*g(j); g(j) = cs(j)*g(j);
    relres = abs(g(j+1))/nb;
    if relres <= tol || j == maxit, break; end
    if j + 1 > size(V, 2), V(:, end+16) = 0; end
    V(:, j+1) = w/norm(w);
end
x = V(:, 1:j)*(H(1:j, 1:j)\g(1:j));
end

function x = csolve(R, q, b)
x = zeros(size(b)); x(q) = R\(R'\b(q));
end

function X = cheb_mass(M, dM, B, its)
% Chebyshev semi-iteration for M X = B with Jacobi preconditioning; for Q1 elements in 2D
% the eigenvalues of diag(M)^{-1} M lie in [1/4, 9/4] (Wathen and Rees, 2008)
theta = 5/4; delta = 1; sig = theta/delta; rho = 1/sig;
X = zeros(size(B)); Rs = B; Dx = (Rs./dM)/theta;
for i = 1:its
    X = X + Dx; Rs = Rs - M*Dx;
    rho1 = 1/(2*sig - rho); Dx = rho1*rho*Dx + (2*rho1/delta)*(Rs./dM); rho = rho1;
end
end

function s = maxstep(x, dx, lo, hi)
% largest step s such that lo <= x + s*dx <= hi
s = Inf;
i = dx < 0; if any(i(:)), s = min(s, min((lo - x(i))./dx(i))); end
i = dx > 0 & isfinite(hi); if any(i(:)), s = min(s, min((hi - x(i))./dx(i))); end
end

function v = getopt(s, f, d)
if isfield(s, f) && ~isempty(s.(f)), v = s.(f); else, v = d; end
end
