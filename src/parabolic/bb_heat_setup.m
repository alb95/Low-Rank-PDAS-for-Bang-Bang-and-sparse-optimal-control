function H = bb_heat_setup(n, nt, T, bc)
%BB_HEAT_SETUP  Space-time discretization of the heat equation in two space dimensions,
%   y_t - Delta y = u on (0,1)^2 x (0,T), y(0) = 0 (Section 5 of the paper).
%
%   H = BB_HEAT_SETUP(n, nt, T)        homogeneous Dirichlet conditions
%   H = BB_HEAT_SETUP(n, nt, T, bc)    other boundary conditions / terms, see below
%
%   Space: 5-point Laplacian on n x n interior nodes, K = Q*diag(lam_i + lam_j)*Q.
%   Time: nt steps of length tau = T/nt, the control is constant on each step, and
%       y_k = E y_{k-1} + tau S u_k,   E = exp(-tau K),  S = exp(-tau K/2),   k = 1..nt
%   (exponential integrator: the exact solution for a piecewise constant control, with the
%   midpoint rule on the source term). Both E and S are exactly separable: in the
%   eigenbasis E = diag(e) (x) diag(e), e = exp(-tau*lam), and S = diag(s) (x) diag(s),
%   s = exp(-tau*lam/2), so one time step maps a rank-r matrix to a rank-r matrix.
%   Space-time grid functions are n x n x nt arrays (mode 1 = x, mode 2 = y, mode 3 = t).
%
%   Solution operator Phi: y = Phi(u). Its transpose is the discrete adjoint,
%       q_nt = r_nt,  q_k = r_k + E q_{k+1},  Phi'(r)_k = tau S q_k,
%   and the optimality system is y = Phi(u), p = Phi'(y - y_d), u = bb_control_law(p)
%   (the uniform weight tau*h^2 of the discrete norms is dropped: it does not change the
%   minimizer).
%
%   Fields: n, h, x, lam, nt, T, tau, t, e, s, sfac (= 1/2), and the full-grid handles
%   phi, phit and G = phit o phi (for the reference solver; no n^2 x n^2 matrix is stored).
%   1D eigenbasis V (the low-rank solvers only use these handles, so any orthonormal
%   eigenbasis of a 1D operator works): tos(X) = V'*X (physical -> spectral, columnwise),
%   froms(X) = V*X, brows(r, idx) = V(idx, 1:r).
%
%   bc = 'dirichlet' (default): vertex grid x_i = i/(n+1), V = DST-I (bb_sine_tr).
%   bc = struct('type', 'robin', 'Bi', Bi): heat loss through the boundary,
%       dy/dn + Bi*y = 0, cell-centred grid x_i = (i-1/2)/n, ghost values from the Robin
%       condition, V from a dense eigendecomposition of the 1D operator (computed once).
%   Optional bc.sigma >= 0: heat loss through the faces of a plate,
%       y_t - Delta y + sigma y = u (sigma/2 is added to the 1D eigenvalues).
%   Optional bc.b = [bx by] (Dirichlet only): constant convection,
%       y_t - Delta y + b.grad y = u, central differences. The 1D operators
%       A_x = T + bx D are not symmetric, but the propagator is still a Kronecker product,
%       E(Y) = Ex*Y*Ey', Ex = expm(-tau A_x): the solvers then work with physical factors
%       (tos = froms = identity) and the dense 1D propagators H.Ex, H.Ey, H.Exs, H.Eys; the
%       correction on the inactive set uses their Galerkin projections on the first sine
%       modes (H.Exr, H.Eyr, H.Exsr, H.Eysr).
if nargin < 4 || isempty(bc), bc = 'dirichlet'; end
if ischar(bc), bc = struct('type', bc); end
switch lower(bc.type)
    case 'dirichlet'
        H = bb_laplace_fd(n, false);
        H.tos = @bb_sine_tr; H.froms = @bb_sine_tr; H.brows = @(r, idx) bb_sine_basis(n, r, idx);
    case 'robin'
        h = 1/n; H.n = n; H.h = h; H.x = ((1:n)' - 0.5)*h; H.Bi = bc.Bi;
        rho = (1 - bc.Bi*h/2)/(1 + bc.Bi*h/2);              % ghost value y_0 = rho*y_1
        T1 = full(spdiags(ones(n,1)*[-1 2 -1], -1:1, n, n));
        T1(1,1) = 2 - rho; T1(n,n) = 2 - rho; T1 = T1/h^2;
        [V, D] = eig((T1 + T1')/2); [lam, o] = sort(diag(D)); V = V(:, o);
        H.lam = lam; H.V = V;
        H.tos = @(X) V'*X; H.froms = @(X) V*X; H.brows = @(r, idx) V(idx, 1:r);
    otherwise
        error('bb_heat_setup: unknown boundary condition %s', bc.type);
end
if isfield(bc, 'sigma') && ~isempty(bc.sigma), H.lam = H.lam + bc.sigma/2; H.sigma = bc.sigma; else, H.sigma = 0; end
H.bc = bc.type; H.nt = nt; H.T = T; H.tau = T/nt; H.t = H.tau*(1:nt)';
H.e = exp(-H.tau*H.lam);
H.sfac = 1/2;                                       % midpoint rule on the source
H.s = exp(-H.sfac*H.tau*H.lam);
if isfield(bc, 'b') && ~isempty(bc.b) && any(bc.b ~= 0)
    if ~strcmpi(bc.type, 'dirichlet'), error('bb_heat_setup: convection only with Dirichlet'); end
    e1 = ones(n, 1); T1 = spdiags([-e1 2*e1 -e1], -1:1, n, n)/H.h^2;
    D1 = spdiags([-e1 0*e1 e1], -1:1, n, n)/(2*H.h);
    H.b = bc.b; Ax = full(T1 + bc.b(1)*D1); Ay = full(T1 + bc.b(2)*D1);
    H.Ex = expm(-H.tau*Ax); H.Ey = expm(-H.tau*Ay);
    H.Exs = expm(-H.sfac*H.tau*Ax); H.Eys = expm(-H.sfac*H.tau*Ay);
    H.tos = @(X) X; H.froms = @(X) X;
    H.Exr = @(r) bb_sine_basis(n, r)'*H.Ex*bb_sine_basis(n, r);
    H.Eyr = @(r) bb_sine_basis(n, r)'*H.Ey*bb_sine_basis(n, r);
    H.Exsr = @(r) bb_sine_basis(n, r)'*H.Exs*bb_sine_basis(n, r);
    H.Eysr = @(r) bb_sine_basis(n, r)'*H.Eys*bb_sine_basis(n, r);
    P = struct('Ex', H.Ex, 'Ey', H.Ey, 'Exs', H.Exs, 'Eys', H.Eys, 'tau', H.tau);
    H.phi  = @(U) conv_fwd(P, U);
    H.phit = @(R) conv_adj(P, R);
    H.G    = @(U) conv_adj(P, conv_fwd(P, U));
    return
end
tos = @(X) tr2(H.tos, X); froms = @(X) tr2(H.froms, X);
H.phi  = @(U) froms(prop_fwd(H, tos(U)));
H.phit = @(R) froms(prop_adj(H, tos(R)));
H.G    = @(U) froms(prop_adj(H, prop_fwd(H, tos(U))));
end

function Y = conv_fwd(P, U)
Y = zeros(size(U)); y = zeros(size(U, 1));
for k = 1:size(U, 3), y = P.Ex*y*P.Ey' + P.tau*(P.Exs*U(:,:,k)*P.Eys'); Y(:,:,k) = y; end
end

function Pq = conv_adj(P, R)
Pq = zeros(size(R)); q = zeros(size(R, 1));
for k = size(R, 3):-1:1, q = R(:,:,k) + P.Ex'*q*P.Ey; Pq(:,:,k) = P.tau*(P.Exs'*q*P.Eys); end
end

function X = tr2(f, X)
% apply the 1D transform f in modes 1 and 2 of an n x n x nt array
[n, ~, nt] = size(X);
X = reshape(f(reshape(X, n, [])), n, n, nt);
X = permute(X, [2 1 3]);
X = reshape(f(reshape(X, n, [])), n, n, nt);
X = permute(X, [2 1 3]);
end

function Y = prop_fwd(H, U)
Ed = H.e*H.e'; Sd = H.s*H.s'; Y = zeros(size(U)); y = zeros(H.n);
for k = 1:H.nt
    y = Ed.*y + H.tau*Sd.*U(:,:,k); Y(:,:,k) = y;
end
end

function P = prop_adj(H, R)
Ed = H.e*H.e'; Sd = H.s*H.s'; P = zeros(size(R)); q = zeros(H.n);
for k = H.nt:-1:1
    q = R(:,:,k) + Ed.*q; P(:,:,k) = H.tau*Sd.*q;
end
end
