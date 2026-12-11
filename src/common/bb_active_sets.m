function [c, I, key, sh] = bb_active_sets(p, beta, gamma, ua, ub)
%BB_ACTIVE_SETS  Active sets read from the adjoint p, for ua < 0 < ub.
%   A+ : u = ub              (p < -gamma - beta*ub)
%   A- : u = ua              (p >  gamma - beta*ua)
%   Z  : u = 0               (|p| <= gamma)
%   I  : u linear in p,  u = -(p + gamma)/beta  or  -(p - gamma)/beta  (thin strips)
%   Output: c = control on the active sets (ub on A+, ua on A-, 0 elsewhere: bounded values),
%   I = logical mask of the linear part, key = int8 code of the sets (to detect changes),
%   sh = shift on I: u = (sh - p)/beta on I, sh = -gamma on the I+ strip, +gamma on I-.
%   So u = c + I.*(sh - p)/beta. The huge constants -+gamma/beta are kept out of c on purpose:
%   c is compressed to low rank, and on I only the bounded value u in [ua, ub] is an unknown.
if nargin < 3 || isempty(gamma), gamma = 0; end
if nargin < 4 || isempty(ua), ua = -1; end
if nargin < 5 || isempty(ub), ub = 1; end
Ap = p < -gamma - beta*ub;
Am = p >  gamma - beta*ua;
Ip = ~Ap & (p < -gamma);
Im = ~Am & (p >  gamma);
c = ub*double(Ap) + ua*double(Am);
sh = -gamma.*double(Ip) + gamma.*double(Im);   % gamma: scalar or an array that broadcasts against p
I = Ip | Im;
key = int8(Ap) - int8(Am) + 2*(int8(Ip) - int8(Im));
end
