function H = bb_heat3_setup(n, nt, T, full_grid, bc)
%BB_HEAT3_SETUP  Heat equation in three space dimensions,
%   y_t - Delta y = u on (0,1)^3 x (0,T), y(0) = 0 (Section 5 of the paper).
%
%   H = BB_HEAT3_SETUP(n, nt, T)                 Dirichlet, low-rank solver only
%   H = BB_HEAT3_SETUP(n, nt, T, full_grid, bc)
%
%   7-point Laplacian on n^3 interior nodes and, in time, the scheme of bb_heat_setup:
%   y_k = E y_{k-1} + tau S u_k with E = e (x) e (x) e and S = s (x) s (x) s in the
%   eigenbasis, e = exp(-tau*lam), s = exp(-tau*lam/2). One time step scales the three TT
%   cores of a slice: no approximation.
%   Fields: n, h, x, lam, nt, T, tau, t, e, s, sfac (= 1/2) and the 1D basis handles tos,
%   froms, brows (as in bb_heat_setup). The z direction has its own copies of the 1D fields
%   (nz = n, z, hz, lamz, tosz, fromsz, browsz, ez, sz), used by the 3D solvers.
%   full_grid (default false): also the handles phi, phit, G = phit o phi on
%   n x n x n x nt arrays (reference only), so that bb_heat_pdas_full works unchanged.
%   bc = 'dirichlet' (default) or struct('type', 'robin', 'Bi', Bi, 'sigma', sigma): Robin
%   conditions on all faces (cell-centred grid, dense 1D eigenbasis) and an optional
%   reaction term sigma (sigma/3 is added to the 1D eigenvalues).
if nargin < 4, full_grid = false; end
if nargin < 5 || isempty(bc), bc = 'dirichlet'; end
if ischar(bc), bc = struct('type', bc); end
if strcmpi(bc.type, 'dirichlet')
    H = bb_laplace_fd(n, false);
    H.tos = @bb_sine_tr; H.froms = @bb_sine_tr; H.brows = @(r, idx) bb_sine_basis(n, r, idx);
else
    H2 = bb_heat_setup(n, 1, 1, struct('type', bc.type, 'Bi', bc.Bi));   % reuse the 1D Robin basis
    H = struct('n', n, 'h', H2.h, 'x', H2.x, 'lam', H2.lam, 'V', H2.V, 'Bi', bc.Bi);
    H.tos = H2.tos; H.froms = H2.froms; H.brows = H2.brows;
end
H.sigma = 0;
if isfield(bc, 'sigma') && ~isempty(bc.sigma), H.lam = H.lam + bc.sigma/3; H.sigma = bc.sigma; end
H.bc = bc.type;
H.nz = n; H.z = H.x; H.hz = H.h; H.lamz = H.lam;      % z direction: same 1D operator
H.tosz = H.tos; H.fromsz = H.froms; H.browsz = H.brows;
H.nt = nt; H.T = T; H.tau = T/nt; H.t = H.tau*(1:nt)'; H.e = exp(-H.tau*H.lam);
H.sfac = 1/2;                                       % midpoint rule on the source
H.s = exp(-H.sfac*H.tau*H.lam);
H.ez = exp(-H.tau*H.lamz); H.sz = exp(-H.sfac*H.tau*H.lamz);
if ~full_grid, return; end
E3 = H.e .* H.e' .* reshape(H.ez, 1, 1, H.nz); S3 = H.s .* H.s' .* reshape(H.sz, 1, 1, H.nz);
tos = @(X) tr4(H.tos, H.tosz, X); froms = @(X) tr4(H.froms, H.fromsz, X);
H.phi  = @(U) froms(fwd(H, E3, S3, tos(U)));
H.phit = @(R) froms(adj(H, E3, S3, tos(R)));
H.G    = @(U) froms(adj(H, E3, S3, fwd(H, E3, S3, tos(U))));
end

function X = tr4(f, fz, X)
% 1D transforms in the three space modes of an n x n x nz x nt array (f in x and y, fz in z)
s = size(X); if numel(s) < 4, s(4) = 1; end; n = s(1);
X = reshape(f(reshape(X, n, [])), s);
X = permute(X, [2 1 3 4]); X = reshape(f(reshape(X, n, [])), s); X = permute(X, [2 1 3 4]);
X = permute(X, [3 2 1 4]); sz = size(X); if numel(sz) < 4, sz(4) = 1; end
X = reshape(fz(reshape(X, s(3), [])), sz); X = permute(X, [3 2 1 4]);
end

function Y = fwd(H, E3, S3, U)
Y = zeros(size(U)); y = zeros(H.n, H.n, H.nz);
for k = 1:H.nt, y = E3.*y + H.tau*S3.*U(:,:,:,k); Y(:,:,:,k) = y; end
end

function P = adj(H, E3, S3, R)
P = zeros(size(R)); q = zeros(H.n, H.n, H.nz);
for k = H.nt:-1:1, q = R(:,:,:,k) + E3.*q; P(:,:,:,k) = H.tau*S3.*q; end
end
