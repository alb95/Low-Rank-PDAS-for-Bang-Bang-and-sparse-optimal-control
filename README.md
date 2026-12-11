# Low-rank PDAS for bang-bang and sparse optimal control

MATLAB code for the paper

> A. Bucci and J. W. Pearson, *A Low-Rank Primal-Dual Active-Set Method for Bang-Bang and
> Sparse Optimal Control*, submitted to SIAM Journal on Scientific Computing.

The code solves PDE-constrained optimization problems with box constraints and an optional
L1 (sparsity) term,

    min 1/2 ||y - y_d||^2 + beta/2 ||u||^2 + gamma ||u||_1
    s.t.  state equation (Poisson or heat equation),  ua <= u <= ub,

by a primal-dual active-set (PDAS) method in which **the only unknown is the adjoint `p`**,
stored in low-rank form: a matrix factorization `p = A*B'` in two dimensions, a tensor train
in three dimensions, one factorization per time slice for the heat equation. The control is
never stored: it is a pointwise function of the adjoint,
`u = min(max(-shrink(p, gamma)/beta, ua), ub)`, and its active sets are read from the factors
of `p` with a certified test. Nothing of the size of the full grid is formed.

## Requirements

MATLAB R2016b or newer, no toolboxes (the paper uses R2026a). Everything runs on a laptop;
the paper uses 8 threads (`maxNumCompThreads(8)`).

## Quick start

```matlab
setup                   % adds src/ to the path
check01_solvers         % about 1 minute: every line should end with [ok]
ex02_elliptic_2d        % the 2D table of the paper
run_all                 % everything, in order (several hours)
```

Every script has its parameters at the top. The output is printed in the command window, and
the tables are saved in `results/` (one `.mat` file per script; `run_all` also saves the
printed output there). `NaN` in a column means "not computed", for example the error with
respect to the full-grid solver on grids where the full-grid solver is not run.

## Experiments

They follow the order of the paper (Section 7 unless stated otherwise). The times are
approximate, on a laptop with 8 threads.

| script | paper | time |
|---|---|---|
| `ex01_model_problem` | Figures 1 and 2 (Section 3): the elliptic model problem; bang-bang control of high rank, adjoint of low rank | seconds |
| `ex02_elliptic_2d` | Table "Elliptic model problem" and the paragraph on truncating the control | 3 + 10 min |
| `ex03_boundary_data` | Table "Dirichlet data or a full-rank target" (and Remark on non-homogeneous Dirichlet data, Section 5) | 2 min |
| `ex04_pps_benchmark` | Table "Benchmark of Pearson, Porcelli and Stoll": low-rank PDAS vs interior-point method | 2 min + 30 min (IPM) |
| `ex05_heat_2d` | Table "Heat equation in two space dimensions" and Figure "bang-off-bang control" | 15 min + 1.5 h (n = 4095) |
| `ex06_elliptic_3d` | Table "3D problems" (top) and Figure "Elliptic problem in three dimensions" | 5 min + 20 min (n = 2047) |
| `ex07_heat_3d` | Table "3D problems" (bottom) | 35 min |
| `ex08_heating_plate` | Table "Heating applications" (top) and Figure "Steel plate" | 3 min |
| `ex09_heating_cube` | Table "Heating applications" (bottom) | 2 min |
| `ex10_limits` | "Where the method stops paying off": wide inactive set, convection, non-separable coefficient | 40 min |

The timings depend on the machine; the iteration counts, ranks and errors should match the
paper. The figures are drawn with MATLAB for a quick look (the figures of the paper are
drawn with pgfplots from the same data).

## Checks (not in the paper)

| script | what it checks | time |
|---|---|---|
| `check01_solvers` | 17 correctness checks: fast solvers vs sparse solves, the full-grid PDAS satisfies the discrete optimality system, the run encoding of the active sets equals the pattern read on the full grid, every low-rank solver reproduces the full-grid solver (2D, 3D, heat 2D and 3D, convection, variable coefficient, heating application) | 1 min |
| `check02_exact_elliptic` | convergence to an exact solution of the continuous problem (manufactured solution with curved switching lines), Poisson in 2D and 3D: second order in h, the same errors for the full-grid and the low-rank solvers | 1 min |
| `check03_exact_heat` | the same for the heat equation in 2D and 3D + time: first order (tau = h) | 2 min |

## Code

```
setup.m, run_all.m
experiments/   ex01 ... ex10 (paper)
checks/        check01 ... check03
src/common/    control law, active sets, reading the active sets as runs
               (bb_pattern_runs), products with the run encoding, rounding, sine transforms
src/elliptic/  2D: discrete Laplacian, exponential sums, full-grid PDAS (bb_pdas_full),
               low-rank PDAS (bb_pdas_lowrank), step (iii) (bb_strip_correction),
               variable coefficient (bb_varcoef_setup, bb_pdas_lowrank_ka)
src/parabolic/ heat equation in 2D: time stepping (bb_heat_setup), full-grid and low-rank
               PDAS (bb_heat_pdas_full, bb_heat_pdas_lowrank), targets, interior-point
               method of the benchmark (bb_ipm_pps)
src/threed/    3D: tensor trains x | y | z, low-rank PDAS for Poisson (bb_pdas3_lowrank)
               and for the heat equation (bb_heat3_pdas_lowrank)
src/applications/  the heating problems (steel plate and steel cube)
```

All functions start with `bb_` and have a help text (`help bb_pdas_lowrank`). The main
solvers follow the three steps of the method in the paper:

1. **read the active sets** from the factors of `p`, row by row, as runs of constant
   category, with a certified bound on the variation of each row between coarse samples
   (`bb_pattern_runs`);
2. **right-hand side**: the control frozen on the active sets is projected on the first
   `r_f` sine frequencies (exactly, from the runs), and `K^{-2}` (or `Phi'*Phi` in time) is
   applied in the eigenbasis;
3. **Newton correction on the inactive set**, a thin set of points, with the operator
   projected on `r_s` frequencies per direction (`bb_strip_correction`, `bb_heat_strip`,
   `bb_strip3`, `bb_heat3_strip`).

Conventions: grid functions are `n x n` (or `n x n x n`) arrays with `n` interior nodes per
direction, mode 1 = x1; space-time functions are stored by time slices; the full-grid
solvers (`bb_pdas_full`, `bb_heat_pdas_full`) are the references and work on the full arrays.
The sine transforms (`bb_sine_tr`) use either the FFT or a dense product with the sine
matrix, whichever is faster on the machine for the given size.

## License

MIT, see `LICENSE`.
