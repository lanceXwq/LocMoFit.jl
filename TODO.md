# To-do

## Major

### Accuracy

1. **Localizations outside the selected ROI.** The background density is uniform over the ROI's volume V, so localizations beyond V (and signal cut off at the ROI's edge) break its normalization. Simulate the case with DynMoSim and measure the bias.
2. **Axis guess from the membrane side, which needs the localizations around the site.** Sites sit on the cell membrane: the interior side has more localizations (signal and background), the exterior is mostly dark. Use that asymmetry to guess the starting axis and its sign. Most of the asymmetry lies outside the site's ROI, which `run_locmofit` does not receive now: on Pallavi's 20 yeast LateSites ROIs (2D side views, ROI radius 150 nm), the line through the site's center with the most localizations on one side, counted 150–800 nm from it, gives the direction into the cell within 45° of the hand-drawn direction line on 19 of 20 sites (median 7°), while the localizations inside the ROI give it within 45° on only 14 (median 25°), and there mostly from the structure's own shape (the cap below the ring) (`../results/LocMoFit.jl/membrane_side_2026-12-01/`). So the guess needs the site's surroundings, from the caller (the SMAPpy plugin, which has the whole field), for example as a helper that turns them into a starting `axis`. The membrane band of neighboring sites sets the direction, and the sparse cytoplasm against the empty exterior sets the sign; a second stretch of membrane nearby misleads it (1 of 20).
3. **Which way a cap bends.** A directional (von Mises–Fisher) prior on the axis. For a SpCapRing it needs a positive prior on `z2` too, since the likelihood is invariant under (n, z2, κ′) → (−n, −z2, −κ′).
4. **SpCapRing: the cap is often smaller than the ring.** Use it to improve the start, or as a prior on the ratio of the cap's size to the ring's.
5. **The fitted blur is low on blurred sites.** On sites simulated with a 10 nm blur, σ comes out 0.4–1.0 nm low, about half of one fit's scatter; the bias shrinks about as 1/N and half of it comes from fitting the structure to the same localizations (`DESIGN.md`, The blur prior). A single fit is within its error, but a mean over many sites is not, which matters once σ measures a structure's thickness (a blur per component). Candidates: a restricted likelihood (the structure's parameters integrated out by a Laplace approximation, −½ log det of their Hessian added to the loss), or a parametric bootstrap per site.
6. **Float32 fits far from the origin.** Cap fits at 100 µm stop early, up to 2.8× their statistical error from the optimum (`DESIGN.md`). Candidates: center the localizations on the site inside `run_locmofit` (and add the center back on output), or fixed-point numbers where Float32 loses resolution (coordinates in integer units of 2⁻ᵏ nm, or an integer accumulator for the loss sum). Measure Float32 at 100 µm against the origin and against Float64. Mirror the fix in LocMoFitPy.

### Performance

1. **Threaded fits of many sites crash rarely** (memory corruption, cause unknown; `AGENTS.md`, Many sites). Find the cause, so that sites can be fitted in threads (5.7× faster on 8 threads).

### Simplicity

1. **Readable names for the geometric parameters.** The parameters are single letters or symbols (`x`, `y`, `z`, `r`, `s`, `alpha`, `vx`, `vy`, `sigma`, `omega2`), and in a composite they gain the component's number (`z2`, `r1`, `alpha2`, `sigma1`), so that a name alone says little: `z2` is the second component's position, not a second z, and `vx`, `vy` are tangent-chart coordinates, not velocities. Rename them so that each says what it is (for example `radius`, `scale`, `half_angle`, `axis_u`/`axis_v`, `blur`), ASCII only, together with the quantities priors are stated in (`kappa`, `axis`, the fractions), the component report and the docs. A breaking change: mirror it in LocMoFitPy (its parity tests, `julia_fits.json`, the SMAPpy plugin's columns and the notebooks' parameter files) in the same release.

### Extensibility

1. **Start from the original LocMoFit's fits.** A helper script (not package code) that reads MATLAB LocMoFit's fitted parameters (for example from an `_sml.mat`) and turns them into starting values in LocMoFit.jl's parametrization.

## Minor

1. The size prior's spread, and per-model defaults.
2. 2D starts: along a given axis (`z2`, the ring's position); a 2D ring started untilted stays untilted, since the projection is even in the tilt.
3. The prior types' names clash with Distributions.jl's.
4. A helper to choose `spacing`.
5. Features of MATLAB LocMoFit still open (several channels, scale, point weights, passing parameters between fits, cascades, AIC, the expected log-likelihood, confidence intervals): see `MATLAB_DIFFERENCES.md`.
6. **The background density from outside the site.** With the localizations as a point process of intensity β + S·p_s(x) (β the background density, S the expected signal count), the log-likelihood is Σ log(β + S p_s(xᵢ)) − βV − S∫_ROI p_s; with β given rather than fitted, βV is a constant, so the ROI's volume drops out of the fit, and the last term accounts for signal cut off at the ROI's edge. β could come from SMAPpy, which may have a rough estimate of the background density (localizations per volume away from structures, or around each ROI). A background that varies across the cell makes one β wrong.
