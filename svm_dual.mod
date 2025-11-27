# SVM Dual Formulation (Scalar Form)
# Maximize: sum(λ_i) - (1/2) * sum_i sum_j λ_i * λ_j * y_i * y_j * K_ij
# Subject to: sum(λ_i * y_i) = 0
#             0 <= λ_i <= nu for all i

param m >= 1 integer;
param n >= 1 integer;
param nu > 0 default 1.0;

# Data
param X{1..m, 1..n};
param y{1..m} in {-1, 1};

# Compute kernel matrix 
param K{i in 1..m, j in 1..m} := sum{k in 1..n} X[i,k] * X[j,k];

var lambda{1..m} >= 0, <= nu;

maximize Dual_objective:
    sum{i in 1..m} lambda[i] - 
    0.5 * sum{i in 1..m, j in 1..m} lambda[i] * lambda[j] * y[i] * y[j] * K[i,j];

subject to balance_constraint:
    sum{i in 1..m} lambda[i] * y[i] = 0;