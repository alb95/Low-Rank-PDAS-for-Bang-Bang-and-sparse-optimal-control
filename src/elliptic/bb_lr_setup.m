function S = bb_lr_setup(S, epsq, hq)
%BB_LR_SETUP  Exponential sum for 1/s on [2 lam_min, 2 lam_max] (Section 4 of the paper):
%   1/s ~ sum_k w_k exp(-t_k s)    (trapezoidal rule for 1/s = int exp(-s e^tau + tau) dtau),
%   so that K^{-1}(A*B') ~ sum_k w_k (e^{-t_k T} A)(e^{-t_k T} B)' stays in factored form.
%   Adds S.E (n x m, column k = sqrt(w_k) exp(-t_k lam)) and S.quad_err (max relative error
%   on [2 lam_min, 2 lam_max]). epsq: target relative accuracy (1e-10); hq: step of the
%   trapezoidal rule (0.35). Used by bb_kinv_lr.
if nargin < 2 || isempty(epsq), epsq = 1e-10; end
if nargin < 3 || isempty(hq), hq = 0.35; end
smin = 2*S.lam(1); smax = 2*S.lam(end);
tau = log(epsq/smax):hq:(log(log(1/epsq)/smin) + 1);
t = exp(tau); w = hq*t;
S.E = exp(-S.lam*t) .* sqrt(w);
s = logspace(log10(smin), log10(smax), 400)';
S.quad_err = max(abs(s.*(exp(-s*t)*w') - 1));
end
