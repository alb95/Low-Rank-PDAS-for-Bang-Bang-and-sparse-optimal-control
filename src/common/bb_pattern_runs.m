function R = bb_pattern_runs(A, B, beta, gamma, ua, ub, opts)
%BB_PATTERN_RUNS  Step (i): read the active sets from p = A*B' as row-wise runs, with a
%   certified test (Section 4 of the paper, "Step (i): reading the pattern").
%
%   R = BB_PATTERN_RUNS(A, B, beta, gamma, ua, ub, opts)
%
%   The n x n pattern is never formed. Every row of the control is piecewise constant with
%   few jumps (p is smooth), so it is stored as runs [j0, j1] with a category
%       1: u = ub            p < L1
%       2: inactive (linear) L1 <= p < -gamma
%       3: u = 0             |p| <= gamma
%       4: inactive (linear) gamma < p <= L4
%       5: u = ua            p > L4
%   with L1 = -gamma - beta*ub, L4 = gamma - beta*ua (as in bb_active_sets).
%
%   p is evaluated on M coarse columns of every row (one product A*B(jc,:)'), and densely
%   only inside the coarse intervals that are flagged. A coarse interval of length len is
%   flagged if its end points are in different categories or in an inactive one, or if a
%   level L could be crossed inside it although both end points are on the same side:
%       min_ends |p - L| <= Gamma * len^2 / 8,
%   where Gamma bounds the second difference of the row on the interval. Since
%   D2 p(i,:) = A(i,:) * D2 B', Gamma = min( sum_l |A(i,l)| max_j |D2 B(j,l)|,
%   |A(i,:)| max_j |D2 B(j,:)| ) is computed on the factor B only. By the discrete maximum
%   principle the deviation of the row from its chord is at most Gamma*len^2/8, so an
%   unflagged interval provably contains no change of category: the runs are EXACT.
%   Cost per row: about M + (flagged intervals)*(n/M) evaluations; with M ~ 2 sqrt(n) the
%   fraction of the grid that is read decays like n^{-1/2}.
%
%   A may have fewer rows than B (a subset of the rows of p): then all indices refer to the
%   size(A,1) x size(B,1) pattern.
%   opts: M (default max(32, round(2*sqrt(n)))),
%         oracle (false; true forms the full pattern, for diagnostics only, and sets
%         R.reads_oracle = entries an oracle would read: the coarse samples plus the
%         interior of the coarse intervals where the category really changes).
%
%   Fields of R: n, row, j0, j1, cat (one entry per run), val (value of the control for each
%   category: ub, 0, 0, 0, ua), Ilin (linear indices of the inactive set, ascending =
%   column-major order), shI (shift -gamma / +gamma on Ilin: u = (shI - p)/beta there),
%   lin (indices of the runs in categories 2 and 4), reads (number of entries of p
%   evaluated), reads_oracle.
if nargin < 7, opts = struct(); end
nr = size(A, 1); n = size(B, 1);                  % rows of the pattern, columns
M = getopt(opts, 'M', max(32, round(2*sqrt(n))));
L = [-gamma - beta*ub, -gamma, gamma, gamma - beta*ua];
R.val = [ub, 0, 0, 0, ua];
R.n = n;

jc = unique(round(linspace(1, n, min(M, n))));
nc = numel(jc);
PC = A*B(jc, :)';                                   % nr x nc coarse values
reads = numel(PC);
catC = categ(PC, L);
% certified bound on the deviation of every row from its chord on every coarse interval
D2 = B(1:end-2, :) - 2*B(2:end-1, :) + B(3:end, :);      % second differences of B, j = 2..n-1
D2 = [D2(1, :); D2; D2(end, :)];
d2 = sqrt(sum(D2.^2, 2));
mk = zeros(1, nc - 1); MK = zeros(size(B, 2), nc - 1);
for k = 1:nc-1
    J = jc(k):jc(k+1); mk(k) = max(d2(J)); MK(:, k) = max(abs(D2(J, :)), [], 1)';
end
len = diff(jc);
b2 = sqrt(sum(A.^2, 2)) .* mk;                            % Cauchy-Schwarz
b1 = abs(A)*MK;                                           % sum_l |A(i,l)| max_j |D2 B(j,l)|
var_k = min(b1, b2) .* (len.^2/8);                        % nr x (nc-1)
near = false(nr, nc - 1);
reads_oracle = NaN;
if getopt(opts, 'oracle', false)
    cf = categ(A*B', L); chg = false(nr, nc - 1);
    for k = 1:nc - 1, Jk = jc(k):jc(k+1); chg(:, k) = any(cf(:, Jk) ~= cf(:, jc(k)), 2); end
    lenk = diff(jc(:)); reads_oracle = numel(PC) + sum(chg*(lenk - 1)); clear cf
end
for l = 1:4
    dist = min(abs(PC(:, 1:nc-1) - L(l)), abs(PC(:, 2:nc) - L(l)));
    near = near | (dist <= var_k);
end
lin = (catC == 2) | (catC == 4);
fl = (catC(:, 1:nc-1) ~= catC(:, 2:nc)) | near | lin(:, 1:nc-1) | lin(:, 2:nc);

% All rows at once (no loop over rows): every unflagged coarse interval is one segment,
% every point of a flagged interval is evaluated and is a segment of length one; equal
% neighbours are merged afterwards. The result is identical to a row-by-row reading.
a = jc(1:nc-1); b = jc(2:nc) - 1;                   % coarse interval k covers a(k):b(k)
[iu, ku] = find(~fl);                               % unflagged intervals
[iff, kf] = find(fl);                               % flagged intervals
lenf = reshape(b(kf) - a(kf) + 1, [], 1);
rows_f = repc(iff, lenf);
offs = (1:sum(lenf))' - repc(cumsum([0; lenf(1:end-1)]), lenf) - 1;
cols_f = repc(a(kf), lenf) + offs;
cat_f = zeros(numel(rows_f), 1);
chunk = max(1, floor(2e7/max(1, size(A, 2))));
for s0 = 1:chunk:numel(rows_f)
    t = s0:min(numel(rows_f), s0 + chunk - 1);
    cat_f(t) = categ(sum(A(rows_f(t), :).*B(cols_f(t), :), 2), L);
end
reads = reads + numel(rows_f);
rowsA = [iu; rows_f; (1:nr)'];
jsA = [reshape(a(ku), [], 1); cols_f; n*ones(nr, 1)];
catA = [catC(sub2ind([nr nc], iu, ku)); cat_f; catC(:, nc)];
[~, o] = sort(rowsA*(n + 1) + jsA);
rowsA = rowsA(o); jsA = jsA(o); catA = catA(o);
keep = [true; (diff(catA) ~= 0) | (diff(rowsA) ~= 0)];
R.row = rowsA(keep); R.j0 = jsA(keep); R.cat = catA(keep);
nxt = [R.j0(2:end) - 1; n];
last = [R.row(2:end) ~= R.row(1:end-1); true];     % last run of each row ends at n
nxt(last) = n;
R.j1 = nxt;
% inactive set (categories 2 and 4): enumerate its entries
k = find(R.cat == 2 | R.cat == 4);
R.lin = k;                                          % runs of the inactive set
if isempty(k)
    R.Ilin = zeros(0, 1); R.shI = zeros(0, 1);
else
    lk = R.j1(k) - R.j0(k) + 1;
    ii = repc(R.row(k), lk);
    jj = repc(R.j0(k), lk) + (1:sum(lk))' - repc(cumsum([0; lk(1:end-1)]), lk) - 1;
    cc = repc(R.cat(k), lk);
    [R.Ilin, o] = sort(sub2ind([nr n], ii, jj));
    R.shI = gamma*(cc(o) == 4) - gamma*(cc(o) == 2);
end
R.reads = reads; R.reads_oracle = reads_oracle;
end

function w = repc(v, k)
% repelem with a column result, also for scalars and empty inputs
if isempty(k), w = zeros(0, 1); else, w = reshape(repelem(v(:), k(:)), [], 1); end
end

function c = categ(p, L)
c = 1 + (p >= L(1)) + (p >= L(2)) + (p > L(3)) + (p > L(4));
end

function v = getopt(s, f, d)
if isfield(s, f) && ~isempty(s.(f)), v = s.(f); else, v = d; end
end
