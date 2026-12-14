# Test Suite

Below is a brief description of the examples implemented in the test suite. 
- Examples for Poisson problem with bilateral constraints start with the letter `P`, Maxwell problems start with the letter `M`, and so on.
- Suffixes such as `P01b`, `P01c`, denote different type of a posteriori error estimators. `P01` with no suffix refers to uniform refinement (in convergence studies), or no refinement at all.

## List of Examples

- **P01**: Example constructed starting with a smooth solution in $H^2(\Omega)$, similarly smooth obstacles. The source term is *not* piecewise constant. Solution looks like $u(x,y) \sim x^4$.
- **P02**: Same as P01, but with a more involved solution with no sharp variations. Solution oscillates throughout the domain. The adaptive algorithm ends up refining the whole domain, the way uniform refinement would.
- **P03**: Tent example, piecewise constant source (equal to 0, except on a ball in the middle of the domain). Obstacles are only $C^0$, no exact solution is known.
- **P04**: Karkkainen Benchmark. Source is *not* piecewise constant, obstacles are $C^0$, no known solution. Verify correctness by comparing the contact set $\mathrm{sign}(\lambda_h)$ with already published results.
- **P05**: L-shaped domain, piecewise constant source, solution is in $H^{1+2/3}(\Omega)$, obstacles follow the same regularity. This one needed a larger value of `c_factor` to run.
- **P06**: 3D example on $\Omega = (0,1)^3$. Piecewise constant source $f = 10$ for $y > 1/2$ and $f = -10$ for $y < 1/2$, $u_D = 0$, obstacles $\chi = -z\,\psi(x,y)$ and $\xi = z\,\psi(x,y)$, with $\psi$ the 2D distance from $(x,y)$ to the boundary of the unit square. Obstacles are only $C^0$, no known solution. Rates are taken w.r.t. $h \sim \mathrm{DOFs}^{-1/3}$. `P06b` is the adaptive version (gap estimator, Dörfler marking). `P06c` is `P06b` with a warm-started solver: each mesh starts the semismooth Newton iteration from the previous mesh's active set (prolongated to the refined mesh) and stops as soon as the active set repeats. It runs 5 refinements by default and also reports solve time and how many cells changed label.
