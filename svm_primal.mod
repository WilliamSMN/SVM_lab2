# SVM Primal Formulation
# Minimize: (1/2) * w^T * w + nu * sum(s_i)
# Subject to: y_i * (w^T * phi(x_i) + gamma) + s_i >= 1
#             s_i >= 0

param m >= 1 integer;
param n >= 1 integer;     
param nu > 0 default 1.0;

# Data
param X{1..m, 1..n};               
param y{1..m} in {-1, 1};         

# Decision variables
var w{1..n};
var gamma;
var s{1..m} >= 0;

minimize SVM_objective:
    0.5 * sum{j in 1..n} w[j]^2 + nu * sum{i in 1..m} s[i];

subject to margin_constraint{i in 1..m}:
    y[i] * (sum{j in 1..n} w[j] * X[i,j] + gamma) + s[i] >= 1;