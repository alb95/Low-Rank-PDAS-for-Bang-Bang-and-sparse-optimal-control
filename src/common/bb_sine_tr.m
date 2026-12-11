function Y = bb_sine_tr(X, varargin)
%BB_SINE_TR  Y = Q*X, Q the orthonormal DST-I matrix (Q = Q' = Q^{-1}, as in bb_dst1),
%   applied in the faster of two ways on this machine: by the FFT (bb_dst1, O(n log n) per
%   column) or by a dense BLAS-3 product with Q (O(n^2) per column, but much faster per
%   operation; in MATLAB it wins for square blocks with n up to about 1000, while for thin
%   blocks, such as the factors of the low-rank solver, streaming Q from memory costs more
%   than the FFT). The choice is made once for each n and each width class of X (at most 16,
%   64, 256 or more columns), by timing both on a block of that width; the choice is cached,
%   and Q is stored for the n where the dense product is used.
%   Both solvers (low-rank and full-grid) use this function, so each gets the faster option.
%   bb_sine_tr('mode', m): m = 'auto' (default), 'dst' or 'dense' (forces one of the two,
%       and clears the cache);
%   bb_sine_tr('info'): struct array with the choices made so far;
%   bb_sine_tr('verbose', true): print every choice when it is made (default false).
persistent mode cache Qn QQ verbose
if isempty(mode)
    mode = 'auto'; verbose = false; cache = struct('n', {}, 'w', {}, 'dense', {}, 't', {}); Qn = []; QQ = {};
end
if ischar(X)
    switch X
        case 'mode', mode = varargin{1}; cache = cache([]); Qn = []; QQ = {}; Y = mode;
        case 'info', Y = cache;
        case 'verbose', verbose = varargin{1}; Y = verbose;
        otherwise, error('bb_sine_tr: unknown command %s', X);
    end
    return
end
[n, m] = size(X);
widths = [16 64 256 Inf]; tests = [16 64 256 256];
w = find(m <= widths, 1);
k = find([cache.n] == n & [cache.w] == w, 1);
if isempty(k)
    c = struct('n', n, 'w', w, 'dense', false, 't', [NaN NaN]);
    if strcmp(mode, 'dense'), c.dense = true; end
    if strcmp(mode, 'auto')
        [Q, Qn, QQ] = getQ(n, Qn, QQ);
        mt = min(tests(w), max(n, 1)); B = randn(n, mt); td = inf; tq = inf;
        for rep = 1:5
            t0 = tic; Z = bb_dst1(B); td = min(td, toc(t0)); %#ok<NASGU>
            t0 = tic; Z = Q*B; tq = min(tq, toc(t0)); %#ok<NASGU>
        end
        c.dense = tq < td; c.t = [td tq];
        if c.dense, s = 'dense product'; else, s = 'DST by FFT'; end
        if verbose, fprintf('    [bb_sine_tr] n = %d, blocks of %d columns: %s (DST by FFT %.2e s, dense product %.2e s)\n', ...
            n, mt, s, td, tq); end
    end
    cache(end+1) = c; k = numel(cache);
end
if cache(k).dense
    [Q, Qn, QQ] = getQ(n, Qn, QQ);
    Y = Q*X;
else
    Y = bb_dst1(X);
end
end

function [Q, Qn, QQ] = getQ(n, Qn, QQ)
j = find(Qn == n, 1);
if isempty(j)
    i = (1:n)'; Qn(end+1) = n; QQ{end+1} = sqrt(2/(n+1))*sin(pi*(i*i')/(n+1)); j = numel(Qn);
end
Q = QQ{j};
end
