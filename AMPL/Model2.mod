#Sets
set ASSETS; #393 stocks

#Parameters
param mu{ASSETS}; #annual net return of each stock
param Sigma{ASSETS, ASSETS}; #covaraince between pair of stocks 
param k > 0; #stocks we hold
param R; #Min expected return of the portfolio

#DV
var y{ASSETS} binary; #1 if we pick stock, 0 no pick

#Obj. Func. 
minimize variance: (1/k^2) * sum{i in ASSETS, j in ASSETS} Sigma[i,j]*y[i]*y[j]; #Gets variance of equal weight 

#Constraints
s.t. MinReturn: (1/k) * sum{i in ASSETS} mu[i]*y[i] >= R; #Needs to make at least min return
s.t. Selection: sum{i in ASSETS} y[i] = k; 
