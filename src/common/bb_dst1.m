function Y = bb_dst1(X)
%BB_DST1  Orthonormal DST-I of the columns of X via the FFT:  Y = Q*X,
%   Q(i,j) = sqrt(2/(n+1)) sin(pi i j/(n+1)),  Q = Q' = Q^{-1}.  Cost O(n log n) per column.
n = size(X, 1);
Z = fft([zeros(1, size(X, 2)); X; zeros(1, size(X, 2)); -X(end:-1:1, :)]);
Y = -imag(Z(2:n+1, :))*sqrt(2/(n+1))/2;
if isreal(X), Y = real(Y); end
end
