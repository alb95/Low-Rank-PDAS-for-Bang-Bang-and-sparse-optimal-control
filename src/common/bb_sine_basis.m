function Qr = bb_sine_basis(n, r, rows)
%BB_SINE_BASIS  First r columns of the orthonormal DST-I matrix (the eigenvectors of T),
%   optionally only at the given row indices:  Qr(i,a) = sqrt(2/(n+1)) sin(pi i a/(n+1)).
if nargin < 3, rows = (1:n)'; end
Qr = sqrt(2/(n+1))*sin(pi*rows(:)*(1:r)/(n+1));
end
