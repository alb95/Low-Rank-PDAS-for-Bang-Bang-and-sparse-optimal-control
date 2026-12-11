function [A2, B2] = bb_round_lr(A, B, tol, rmax)
%BB_ROUND_LR  Recompress A*B' to relative Frobenius accuracy tol and rank <= rmax.
if nargin < 4, rmax = []; end
[Qa, Ra] = qr(A, 0); [Qb, Rb] = qr(B, 0);
[U, s, V] = svd(Ra*Rb', 'econ'); s = diag(s);
if s(1) == 0
    A2 = zeros(size(A,1), 1); B2 = zeros(size(B,1), 1); return
end
tail = sqrt(flipud(cumsum(flipud(s.^2))));
r = max(1, nnz(tail > tol*norm(s)));
if ~isempty(rmax), r = min(r, rmax); end
A2 = Qa*(U(:,1:r).*s(1:r)'); B2 = Qb*V(:,1:r);
end
