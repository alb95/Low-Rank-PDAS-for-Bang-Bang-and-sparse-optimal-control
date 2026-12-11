function R = bb_runs_mask(R, mx, my, gamma)
%BB_RUNS_MASK  Restrict a run-encoded pattern (bb_pattern_runs) to a tensor-product control
%   region {(i,j): mx(i) = 1, my(j) = 1}: outside the region u = 0 (category 3).
%   The pattern must be read from the UNMASKED (smooth) p; the mask is applied here exactly,
%   by cutting every run at the ends of the intervals where my = 1 (reading the masked p
%   instead would miss the jumps at the edges of the region).
n = R.n; mx = mx(:) ~= 0; my = my(:) ~= 0;
d = diff([0; my; 0]); a = find(d == 1); b = find(d == -1) - 1;       % on-intervals of my
off = ~[false; my; false]; d = diff([0; off(2:end-1); 0]);
oa = find(d == 1); ob = find(d == -1) - 1;                          % off-intervals
keep = mx(R.row);
row = R.row(keep); j0 = R.j0(keep); j1 = R.j1(keep); cat = R.cat(keep);
lo = max(j0, a'); hi = min(j1, b'); ok = lo <= hi;                  % runs x on-intervals
[r, s] = find(ok);
Rw = row(r); J0 = lo(sub2ind(size(lo), r, s)); J1 = hi(sub2ind(size(hi), r, s)); C = cat(r);
if ~isempty(oa)
    lo = max(j0, oa'); hi = min(j1, ob'); ok = lo <= hi;            % runs x off-intervals
    [r, s] = find(ok);
    Rw = [Rw; row(r)]; J0 = [J0; lo(sub2ind(size(lo), r, s))];
    J1 = [J1; hi(sub2ind(size(hi), r, s))]; C = [C; 3*ones(numel(r), 1)];
end
zr = find(~mx);                                                     % rows outside the region
Rw = [Rw; zr]; J0 = [J0; ones(numel(zr), 1)]; J1 = [J1; n*ones(numel(zr), 1)]; C = [C; 3*ones(numel(zr), 1)];
[~, o] = sortrows([Rw, J0]);
R.row = Rw(o); R.j0 = J0(o); R.j1 = J1(o); R.cat = C(o);
k = find(R.cat == 2 | R.cat == 4);
if isempty(k)
    R.Ilin = zeros(0, 1); R.shI = zeros(0, 1);
else
    len = R.j1(k) - R.j0(k) + 1; c = cumsum(len); st = c - len + 1; m = c(end);
    id = zeros(m, 1); id(st) = 1; id = cumsum(id);                  % run index per entry
    off_in = (1:m)' - st(id);
    ii = R.row(k(id)); jj = R.j0(k(id)) + off_in; cc = R.cat(k(id));
    [R.Ilin, o] = sort(sub2ind([n n], ii, jj));
    R.shI = gamma*(cc(o) == 4) - gamma*(cc(o) == 2);
end
end
