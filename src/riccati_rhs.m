function ds = riccati_rhs(s, A, B, Q, R)
S  = reshape(s, 6, 6);
dS = -(A'*S + S*A - S*B*(R\(B'*S)) + Q); % S stands for our Riccati equation
ds = dS(:);
end