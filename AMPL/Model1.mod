#Sets
set ASSETS; #393 stocks

#Parameters
param mu{ASSETS}; #annual net return of each stock
param Sigma{ASSETS, ASSETS}; #covaraince between pair of stocks 
param k > 0; #stocks we hold
param R; #Min expected return of the portfolio

#DV
var x{ASSETS} >= 0; #What we put in each stock
var y{ASSETS} binary; #1 if we pick stock, 0 no pick

#Obj. Func. 
minimize variance: sum{i in ASSETS, j in ASSETS} Sigma[i,j]*x[i]*x[j]; 

#Constraints
s.t. Full: sum{i in ASSETS} x[i] = 1; #All money is invested
s.t. MinReturn: sum{i in ASSETS} mu[i]*x[i] >= R; #Needs to make at least min return
s.t. Selection: sum{i in ASSETS} y[i] = k; #Select the number of stocks we need
s.t. Link{i in ASSETS}: x[i] <= y[i]; #Stocks only picked if we put money into it