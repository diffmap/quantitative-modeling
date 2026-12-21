# Numerical methods

These four projects tackle different choices in option pricing. Each one measures what happens when I change a numerical setting, such as the grid spacing or the number of simulated paths.

## [Monte Carlo](monte_carlo/report.pdf)

**How much precision does each path buy?** For an arithmetic Asian call, a geometric control variate cuts variance by a factor of about 1,300. Adding Sobol sampling with a Brownian bridge brings that factor to about 43,000.

## [Finite differences](finite_differences/report.pdf)

**Why does gamma turn negative near the strike?** Large time steps make the Crank-Nicolson solution oscillate. Starting with four implicit half steps removes the negative gamma in this example.

## [Fourier methods](fourier_methods/report.pdf)

**Does a setting that works at one year still work at one week?** The COS method needs 64 to 256 terms across five models for a price error below $10^{-6}$ at one year. The one-week Variance Gamma example needs about 8,192 terms for an error of $10^{-5}$.

## [Lattice methods](lattice_methods/report.pdf)

**How much does the choice of tree matter?** At about 200 steps, the Leisen-Reimer tree has roughly one seven-hundredth of the European pricing error of the Cox-Ross-Rubinstein tree. The American put example shows how early exercise changes the implied volatility from SPY quotes.
