function out = bb_pdas_truncated(S, yd, beta, gamma, r, opts)
%BB_PDAS_TRUNCATED  Baseline "standard low-rank" PDAS: the control is an unknown stored in
%   low-rank format, as in low-rank methods that represent state, control and adjoint in the
%   same format. Every iteration: y = K^{-1}(u), p = K^{-1}(y - yd) (exact), active sets
%   from p, the Newton step on the fixed sets (exact, as bb_pdas_full), and then the new
%   control is TRUNCATED to rank r (best rank-r approximation, SVD). All the linear algebra
%   is exact, so the only error is the compression of the control: this isolates what
%   storing the control in low-rank form costs.
%   Returns: u (rank r), J (cost of the truncated control), its, viol (largest violation of
%   the bounds, the truncation of a bang-bang control overshoots like Gibbs), changes (active
%   set changes at the last iteration; > 0 means the iteration did not settle).
%   opts: ua (-1), ub (1), maxit (40).
if nargin < 6, opts = struct(); end
ua = getopt(opts, 'ua', -1); ub = getopt(opts, 'ub', 1); maxit = getopt(opts, 'maxit', 40);
Kyd = S.kinv(yd); u = zeros(S.n); prev = []; ch = NaN;
for it = 1:maxit
    p = S.kinv2(u) - Kyd;
    [c, I, key, sh] = bb_active_sets(p, beta, gamma, ua, ub);
    if ~isempty(prev)
        ch = nnz(key ~= prev);
        if ch == 0, break; end
    end
    prev = key;
    R = S.kinv2(c) - Kyd;
    if nnz(I) > 0
        afun = @(w) beta*w + restrict(S.kinv2(scatter_on(w, I)), I);
        [w, ~] = pcg(afun, sh(I) - R(I), 1e-12, 3000);
        un = c; un(I) = w;
    else
        un = c;
    end
    [U, s, V] = svd(un); r1 = min(r, size(s, 1));
    u = U(:, 1:r1)*s(1:r1, 1:r1)*V(:, 1:r1)';
end
y = S.kinv(u);
out.u = u; out.its = it; out.changes = ch;
out.J = 0.5*sum((y(:) - yd(:)).^2) + beta/2*sum(u(:).^2) + gamma*sum(abs(u(:)));
out.viol = max([0; u(:) - ub; ua - u(:)]);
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
