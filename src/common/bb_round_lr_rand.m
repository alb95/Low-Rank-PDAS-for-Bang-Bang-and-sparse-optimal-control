function [A2, B2] = bb_round_lr_rand(A, B, tol, k0)
%BB_ROUND_LR_RAND  Rounding of A*B' with many columns (m >> rank) by an adaptive randomized
%   range finder with one power iteration (Halko-Martinsson-Tropp): cost O(n m k) instead of
%   the O(n m^2) of the QR-based rounding (bb_round_lr). The sketch size k starts at k0 and is
%   doubled until the last singular value of the sketch is below tol/10 times the first, so
%   that the discarded part is controlled; the result is truncated to relative accuracy tol
%   in the Frobenius norm, as bb_round_lr. Seeded (reproducible).
if nargin < 4 || isempty(k0), k0 = 32; end
[n, m] = size(A);
if m <= 2*k0 || m <= 64, [A2, B2] = bb_round_lr(A, B, tol); return; end
if exist('OCTAVE_VERSION', 'builtin'), randn('state', 1); else, rng(1); end %#ok<RAND>
k = min(k0, m);
while true
    Y = A*(B'*randn(size(B, 1), k));                  % range of A*B'
    [Q, ~] = qr(Y, 0); Y = A*(B'*(B*(A'*Q)));        % one power iteration
    [Q, ~] = qr(Y, 0);
    W = B*(A'*Q);                                    % (A*B')' * Q, so A*B' ~ Q*W'
    [U, s, V] = svd(W, 'econ'); s = diag(s);
    if s(end) <= 0.1*tol*s(1) || k >= min(n, m), break; end
    k = min(2*k, min(n, m));
end
tail = sqrt(flipud(cumsum(flipud(s.^2)))); r = max(1, nnz(tail > tol*norm(s)));
A2 = Q*(V(:, 1:r).*s(1:r)'); B2 = U(:, 1:r);
end
