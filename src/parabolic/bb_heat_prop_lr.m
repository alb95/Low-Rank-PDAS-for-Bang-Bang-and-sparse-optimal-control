function [YA, YB, rk] = bb_heat_prop_lr(H, A, B, dir, tol, rmax)
%BB_HEAT_PROP_LR  Phi or Phi' (bb_heat_setup) on a space-time function stored by time
%   slices in factored form, X(:,:,k) = A{k}*B{k}', all factors in SINE coordinates
%   (apply H.tos to physical factors). One time step is exact on factors,
%   E(A*B') = (e.*A)*(e.*B)', S(A*B') = (s.*A)*(s.*B)', so the only approximation is the
%   rounding (relative accuracy tol, rank <= rmax) of every slice.
%   With convection (H.Ex present) the factors are physical and E(A*B') = (Ex*A)*(Ey*B)'
%   (S: Exs, Eys).
%   dir = 'fwd': y_k = E y_{k-1} + tau S u_k.  dir = 'adj': q_k = r_k + E q_{k+1},
%   out_k = tau S q_k.  rk: rank of every output slice.
if nargin < 6, rmax = []; end
nt = H.nt; e = H.e; s = H.s; tau = H.tau; n = H.n;
YA = cell(nt, 1); YB = cell(nt, 1); rk = zeros(nt, 1);
qa = zeros(n, 0); qb = zeros(n, 0);
if strcmp(dir, 'fwd'), ks = 1:nt; else, ks = nt:-1:1; end
if isfield(H, 'Ex')                 % convection: dense 1D propagators, physical factors
    Ex = H.Ex; Ey = H.Ey; Exs = H.Exs; Eys = H.Eys;
    for k = ks
        if strcmp(dir, 'fwd')
            [qa, qb] = bb_round_lr([Ex*qa, tau*(Exs*A{k})], [Ey*qb, Eys*B{k}], tol, rmax);
            YA{k} = qa; YB{k} = qb;
        else
            [qa, qb] = bb_round_lr([A{k}, Ex'*qa], [B{k}, Ey'*qb], tol, rmax);
            YA{k} = tau*(Exs'*qa); YB{k} = Eys'*qb;
        end
        rk(k) = size(YA{k}, 2);
    end
    return
end
for k = ks
    if strcmp(dir, 'fwd')
        [qa, qb] = bb_round_lr([e.*qa, tau*s.*A{k}], [e.*qb, s.*B{k}], tol, rmax);
        YA{k} = qa; YB{k} = qb;
    else
        [qa, qb] = bb_round_lr([A{k}, e.*qa], [B{k}, e.*qb], tol, rmax);
        YA{k} = tau*s.*qa; YB{k} = s.*qb;
    end
    rk(k) = size(YA{k}, 2);
end
end
