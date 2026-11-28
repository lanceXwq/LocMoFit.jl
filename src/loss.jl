# The likelihood of derivations/derivations.qmd: each localization's density is a mixture of the structure (the mean of Gaussians over each component's model points, the components weighted) and a uniform background.

"""
    loss(u, p)

The objective of a fit: minus the log posterior of the parameters, per localization (derivations/derivations.qmd, @eq-full-posterior). `u` holds the free parameters; `p` (from [`fit_problem`](@ref)) holds the model, the map to all parameters, the unit model (unit points and chart frames) and the rows of each component's points (`ranges`), the localizations and their precisions (`D×N`), the background: whether there is one (with the parameter `omega0` of its fraction) and the log of the field of view's volume, and the priors (`priors`, a tuple of [`PriorTerm`](@ref)s).
"""
function loss(u, p)
    θ = full_parameters(u, p.parameter_map)
    points = model_points(p.model, p.unit_model, θ)
    # the log fractions of the mixture, log softmax(ω₀, 0, ω₂, …) (derivations/derivations.qmd, @eq-logfractions)
    lw = log_weights(p.model, θ)
    if p.background
        lse = logsumexp((θ.omega0, lw...))
        b = θ.omega0 - lse - p.log_volume
    else
        lse = logsumexp(lw)
        b = oftype(first(θ), -Inf)
    end
    ℓ = log_likelihood(
        p.locs, p.loc_prec, points, p.ranges, blurs(p.model, θ), lw .- lse, b
    )
    return -(ℓ + log_prior(p.priors, θ)) / size(p.locs, 2)
end

"""
    log_likelihood(locs, loc_prec, points, ranges, σ, logw, b)

Σₙ log(pₙ + eᵇ) over the localizations (the columns of the `D×N` `locs`, with precisions `loc_prec`), where pₙ is the structure's density at localization n: for each component k, whose model points are the columns `ranges[k]` of `points` (of which the first `D` rows are used), the mean of the Gaussians around its points with per-axis variances `loc_prec² + σ[k]²`, its own blur; the components weighted by `exp.(logw)`. In a fit, `logw` are the log fractions of the components and `b` the log of the background's density times its fraction (derivations/derivations.qmd, @eq-mixture); `b = -Inf` means no background.

The squared distances are formed from differences (not expanded), so the result keeps its precision far from the origin, also in `Float32`. For each localization the terms of its model points are kept, so that [`likelihood_pass`](@ref) computes the gradient from them without evaluating them again; Enzyme uses that gradient through the rule in `rules.jl`.
"""
function log_likelihood(locs, loc_prec, points, ranges, σ, logw, b)
    return first(likelihood_pass(locs, loc_prec, points, ranges, σ, logw, b, Val(false)))
end

"""
    likelihood_pass(locs, loc_prec, points, ranges, σ, logw, b, Val(gradient)) -> (ℓ, ∇ℓ)

[`log_likelihood`](@ref) and, with `Val(true)`, its gradient with respect to `points` (`3×M`), the components' blurs `σ`, `logw` and `b`, as a `NamedTuple` (`nothing` with `Val(false)`). For each localization, the terms of every component are kept in a buffer, one per point, and once the localization's density is known one more pass over them gives the derivatives with respect to the points and each component's variances (derivations/derivations.qmd).
"""
function likelihood_pass(
    locs::AbstractMatrix, loc_prec, points, ranges, σ, logw, b, gradient::Val
)
    return if size(locs, 1) == 3
        likelihood_pass(Val(3), locs, loc_prec, points, ranges, σ, logw, b, gradient)
    else
        likelihood_pass(Val(2), locs, loc_prec, points, ranges, σ, logw, b, gradient)
    end
end

function likelihood_pass(
    ::Val{D},
    locs::AbstractMatrix{T},
    loc_prec::AbstractMatrix{T},
    points::AbstractMatrix{T},
    ranges::NTuple{K,UnitRange{Int}},
    σ::NTuple{K,T},
    logw::NTuple{K,T},
    b::T,
    ::Val{G},
) where {D,T,K,G}
    M = size(points, 2)
    Y = ntuple(d -> points[d, :], Val(D))                  # each coordinate of the points, contiguous
    dY = ntuple(_ -> zeros(T, G ? M : 0), Val(D))
    E = Vector{T}(undef, M)                                # one localization's terms, one per point
    lognorm = map((lw, r) -> lw - log(T(length(r))), logw, ranges)                      # log(wₖ/Mₖ)
    ℓ = db = zero(T)
    dσ = dlogw = ntuple(_ -> zero(T), Val(K))
    for n in axes(locs, 2)
        x = ntuple(d -> locs[d, n], Val(D))
        s² = ntuple(d -> loc_prec[d, n]^2, Val(D))
        # each component's variances v = s² + σₖ², their h = 1/(2v), and the Gaussians' normalization c
        hc = map(σ) do σₖ
            v = map(s² -> s² + σₖ^2, s²)
            return (h=map(v -> inv(2v), v), c=-sum(map(v -> log(T(2π) * v), v)) / 2)
        end
        parts = map((r, hcₖ) -> component_terms!(E, Y, x, hcₖ.h, r), ranges, hc)
        t = map((ln, hcₖ, part) -> ln + hcₖ.c + part.lse, lognorm, hc, parts)
        S = logsumexp(t)
        L = logaddexp(S, b)
        ℓ += L
        if G
            db += 1 - exp(S - L)                           # 1 - the probability that the localization is signal
            g = map(t -> exp(t - L), t)                    # ∂L/∂ each component's t, its lse and c
            dlogw = dlogw .+ g
            # vₖ = s² + σₖ² enters cₖ (∂c/∂v = -h) and hₖ (∂h/∂v = -2h²)
            gσ = ntuple(Val(K)) do k
                h = hc[k].h
                dh = component_gradient!(dY, E, Y, x, h, ranges[k], g[k] / parts[k].sum)
                return 2σ[k] * sum(map((h, dh) -> -g[k] * h - 2h^2 * dh, h, dh))
            end
            dσ = dσ .+ gσ
        end
    end
    G || return ℓ, nothing
    dpoints = zeros(T, size(points))
    for d in 1:D
        dpoints[d, :] .= dY[d]
    end
    return ℓ, (points=dpoints, σ=dσ, logw=dlogw, b=db)
end

# Σ_d h_d (y_dm - x_d)², the exponent of point m's Gaussian. Here and in the loops below, `@inbounds` is written inside every closure: it does not reach into them from the loop, and a bounds check stops the loop from vectorizing.
@inline sqdist(Y::NTuple{D}, x, h, m) where {D} =
    sum(ntuple(d -> @inbounds(h[d] * (Y[d][m] - x[d])^2), Val(D)))

# lse = log Σₘ exp(-qₘ) over the points `r`, with qₘ = sqdist; leaves the terms exp(q_min - qₘ) in E and returns their sum. Two passes (the smallest qₘ, then the terms), which, unlike a running maximum, vectorize.
@inline function component_terms!(E, Y, x, h, r)
    qmin = typemax(eltype(E))
    @inbounds @simd for m in r
        q = sqdist(Y, x, h, m)
        E[m] = q
        qmin = @fastmath min(qmin, q)
    end
    acc = zero(eltype(E))
    @inbounds @simd for m in r
        e = exp_nonpositive(qmin - E[m])
        E[m] = e
        acc += e
    end
    return (lse=log(acc) - qmin, sum=acc)
end

# Adds g·∂lse/∂y_dm to dY and returns g·∂lse/∂h_d, for c = g/acc (g = ∂L/∂lse, acc the sum of the terms in E): with the weights wₘ = E[m]/acc, ∂lse/∂y_dm = -2h_d wₘ (y_dm - x_d) and ∂lse/∂h_d = -Σₘ wₘ (y_dm - x_d)².
@inline function component_gradient!(dY::NTuple{D}, E, Y, x, h, r, c) where {D}
    f = map(h -> -2h * c, h)
    s = ntuple(_ -> zero(c), Val(D))
    @inbounds @simd for m in r
        w = E[m]
        δ = ntuple(d -> @inbounds(Y[d][m] - x[d]), Val(D))
        ntuple(d -> @inbounds(dY[d][m] += f[d] * w * δ[d]), Val(D))
        s = s .+ map(δ -> w * δ^2, δ)
    end
    return map(s -> -c * s, s)
end

# the Taylor coefficients 1/k! of exp, as many as each precision needs
const EXP_TAYLOR_64 = ntuple(k -> 1 / factorial(k - 1), 14)
const EXP_TAYLOR_32 = ntuple(k -> 1.0f0 / factorial(k - 1), 8)

"""
    exp_nonpositive(x)

`exp(x)` for `x ≤ 0`, within one unit in the last place (as `Base.exp`), and 0 where it would be subnormal. Unlike `Base.exp`, which looks up a table, it is plain arithmetic, so that a loop over it vectorizes: x = k·log 2 + r with |r| ≤ log(2)/2, the Taylor polynomial of exp(r), and 2ᵏ from the exponent bits. log 2 is split in two (Cody and Waite) so that k·log 2 is exact enough without a fused multiply-add.
"""
@inline function exp_nonpositive(x::Float64)
    k = round(x * 1.4426950408889634)
    r = muladd(k, -1.9082149292705877e-10, muladd(k, -0.6931471803691238, x))
    # inlined by hand: at this length evalpoly is no longer inlined by itself, and the call would stop vectorization
    p = @inline evalpoly(r, EXP_TAYLOR_64)
    s = reinterpret(Float64, (unsafe_trunc(Int64, k) + 1023) << 52)
    return ifelse(x < -708.0, 0.0, p * s)
end
@inline function exp_nonpositive(x::Float32)
    k = round(x * 1.442695f0)
    r = muladd(k, 2.1219444f-4, muladd(k, -0.693359375f0, x))
    p = evalpoly(r, EXP_TAYLOR_32)
    s = reinterpret(Float32, (unsafe_trunc(Int32, k) + Int32(127)) << 23)
    return ifelse(x < -87.0f0, 0.0f0, p * s)
end

function logsumexp(x::Tuple)
    m = maximum(x)
    return m + log(sum(exp.(x .- m)))
end
logaddexp(a, b) = max(a, b) + log1p(exp(-abs(a - b)))
