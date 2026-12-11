function Y = bb_runs_apply(R, W, transposed)
%BB_RUNS_APPLY  Product of the run-encoded pattern C (bb_pattern_runs) with a block W.
%   Y = BB_RUNS_APPLY(R, W)          Y = C*W     (W is n x k)
%   Y = BB_RUNS_APPLY(R, W, true)    Y = C'*W
%   Cost O((number of runs + n) k): prefix sums for C*W, difference arrays for C'*W.
n = R.n; nr = numel(R.row); v = R.val(R.cat); v = v(:);
if nargin < 3 || ~transposed
    S = [zeros(1, size(W, 2)); cumsum(W, 1)];
    G = v.*(S(R.j1 + 1, :) - S(R.j0, :));                         % one row per run
    Y = sparse(R.row, (1:nr)', 1, n, nr)*G;
else
    G = v.*W(R.row, :);
    D = sparse([R.j0; R.j1 + 1], [(1:nr)'; (1:nr)'], [ones(nr, 1); -ones(nr, 1)], n + 1, nr)*G;
    Y = cumsum(full(D(1:n, :)), 1);
end
Y = full(Y);
end
