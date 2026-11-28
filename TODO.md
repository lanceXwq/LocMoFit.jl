# To-do

## Major

### Accuracy

1. **Torus vs ring.** Test whether a torus fits better than the ring. The ring with the fitted blur σ is already a torus with a Gaussian tube cross-section, so the test is an explicit tube radius (points on the torus surface, or in its volume) against that. The plan (2026-11-27): first a blur per component, so that a composite's ring can be thicker than its cap (done 2026-11-28, `DESIGN.md`, A blur per component), then points mapped onto the torus or a thick cylinder shell with the current parameters, which keeps them equal-area (branch `tube-points`). The blur prior they both need is done (`DESIGN.md`, The blur prior).
2. **Localizations outside the selected ROI.** The background density is uniform over the ROI's volume V, so localizations beyond V (and signal cut off at the ROI's edge) break its normalization. Simulate the case with DynMoSim and measure the bias.
3. **Axis guess from the membrane side.** Sites sit on the cell membrane: the interior side has more localizations (signal and background), the exterior is mostly dark. Use that asymmetry to guess the starting axis and its sign.
4. **Which way a cap bends.** A directional (von Mises–Fisher) prior on the axis. For a SpCapRing it needs a positive prior on `z2` too, since the likelihood is invariant under (n, z2, κ′) → (−n, −z2, −κ′).
5. **SpCapRing: the cap is often smaller than the ring.** Use it to improve the start, or as a prior on the ratio of the cap's size to the ring's.
6. **The fitted blur is low on blurred sites.** On sites simulated with a 10 nm blur, σ comes out 0.4–1.0 nm low, about half of one fit's scatter; the bias shrinks about as 1/N and half of it comes from fitting the structure to the same localizations (`DESIGN.md`, The blur prior). A single fit is within its error, but a mean over many sites is not, which matters once σ measures a structure's thickness (a blur per component). Candidates: a restricted likelihood (the structure's parameters integrated out by a Laplace approximation, −½ log det of their Hessian added to the loss), or a parametric bootstrap per site.
7. **Float32 fits far from the origin.** Cap fits at 100 µm stop early, up to 2.8× their statistical error from the optimum (`DESIGN.md`). Candidates: center the localizations on the site inside `run_locmofit` (and add the center back on output), or fixed-point numbers where Float32 loses resolution (coordinates in integer units of 2⁻ᵏ nm, or an integer accumulator for the loss sum). Measure Float32 at 100 µm against the origin and against Float64. Mirror the fix in LocMoFitPy.

### Performance

1. **Threaded fits of many sites crash rarely** (memory corruption, cause unknown; `AGENTS.md`, Many sites). Find the cause, so that sites can be fitted in threads (5.7× faster on 8 threads).

### Simplicity

### Extensibility

1. **Cylinder with a shell thickness** as a model.
2. **Model points in a volume** once a model is 3D (torus, cylinder shell). The point count then grows with the volume, so check the speed and the `spacing` rule.
3. **Start from the original LocMoFit's fits.** A helper script (not package code) that reads MATLAB LocMoFit's fitted parameters (for example from an `_sml.mat`) and turns them into starting values in LocMoFit.jl's parametrization.

## Minor

1. The size prior's spread, and per-model defaults.
2. 2D starts: along a given axis (`z2`, the ring's position); a 2D ring started untilted stays untilted, since the projection is even in the tilt.
3. The prior types' names clash with Distributions.jl's.
4. A helper to choose `spacing`.
5. Features of MATLAB LocMoFit still open (several channels, scale, point weights, passing parameters between fits, cascades, AIC, the expected log-likelihood, confidence intervals): see `MATLAB_DIFFERENCES.md`.
