using LocMoFit
using LocMoFit:
    Enzyme,
    loss,
    fit_problem,
    ParameterMap,
    free_parameters,
    full_parameters,
    default_parameters,
    unit_points,
    unit_model,
    model_points,
    log_likelihood,
    likelihood_pass,
    exp_nonpositive,
    chart_rotation,
    rotmat
using LinearAlgebra: norm, dot, cross, normalize
using Statistics: mean
using Test
include("tutorial.jl")      # start_params, and the tutorial sites for fit.jl

# Fixed test inputs (no RNG): a deterministic sequence in (-1, 1).
pseudo(i, j) = sin(12.9898i + 78.233j) * 43758.5453 % 1

# Independent geometry (Rodrigues' formula): the unit vector at polar angle θ and azimuth ϕ, the rotation by θ about (-sin ϕ, cos ϕ, 0) that turns z to it, the minimal rotation turning z to a unit vector m, and the pose of an axis with chart coordinates (vx, vy) around a starting axis (θ₀, ϕ₀): that frame, times the minimal rotation to normalize((vx, vy, 1)) in it.
direction(θ, ϕ) = [sin(θ) * cos(ϕ), sin(θ) * sin(ϕ), cos(θ)]
function rodrigues(k, α)
    K = [0 -k[3] k[2]; k[3] 0 -k[1]; -k[2] k[1] 0]
    return [1.0 0 0; 0 1 0; 0 0 1] + sin(α) * K + (1 - cos(α)) * K * K
end
rotation(θ, ϕ) = rodrigues([-sin(ϕ), cos(ϕ), 0.0], θ)
function minrot(m)
    a = cross([0.0, 0, 1], m)
    return if norm(a) < 1e-15
        rodrigues([1.0, 0, 0], 0.0)
    else
        rodrigues(a / norm(a), acos(m[3]))
    end
end
pose(start, vx, vy) = rotation(start...) * minrot([vx, vy, 1] / norm([vx, vy, 1]))

# Parameters away from the defaults, and each component's starting axis (θ₀, ϕ₀), for every model.
const CASES = (
    (
        "Ring",
        Ring(),
        (x=3.0, y=-2.0, z=5.0, r=40.0, vx=0.1, vy=-0.05, sigma=2.0),
        ((0.4, 1.1),),
    ),
    (
        "SphericalCap",
        SphericalCap(),
        (x=3.0, y=-2.0, z=5.0, s=35.0, alpha=1.1, vx=0.1, vy=-0.05, sigma=2.0),
        ((0.4, 1.1),),
    ),
    (
        "DoubleRing",
        DoubleRing(),
        (
            x1=3.0,
            y1=-2.0,
            z1=5.0,
            r1=50.0,
            vx1=0.1,
            vy1=-0.05,
            x2=4.0,
            y2=-3.0,
            z2=45.0,
            r2=55.0,
            vx2=0.05,
            vy2=0.08,
            sigma1=2.0,
            sigma2=3.5,
        ),
        ((0.4, 1.1), (0.2, -0.7)),
    ),
    (
        "SpCapRing",
        SpCapRing(),
        (
            x1=3.0,
            y1=-2.0,
            z1=5.0,
            r1=40.0,
            vx1=0.1,
            vy1=-0.05,
            x2=4.0,
            y2=-3.0,
            z2=85.0,
            s2=25.0,
            alpha2=1.0,
            vx2=0.05,
            vy2=0.08,
            sigma1=2.0,
            sigma2=3.5,
        ),
        ((0.4, 1.1), (0.2, -0.7)),
    ),
)
const SPACING = 4.0
const FOV = 300.0           # side of the field of view (nm)
# the fractions' parameters, away from their defaults: the background's ω₀ = log(f₀/f₁) = −1.2, and composites' shares
fractions(model) = model isa Composite ? (omega0=-1.2, omega2=0.4) : (omega0=-1.2,)
# the starting axes as run_locmofit takes them: theta, phi, or thetak, phik for component k
function axes_init(model, starts)
    return if model isa Composite
        merge(
            (
                NamedTuple{(Symbol(:theta, k), Symbol(:phi, k))}(starts[k]) for
                k in eachindex(starts)
            )...,
        )
    else
        (theta=starts[1][1], phi=starts[1][2])
    end
end

# localizations near the model points, and their precisions
function test_data(model, θ, starts; D=3, every=7)
    Y = model_points(model, unit_model(model, θ, starts; spacing=SPACING), θ)[
        :, 1:every:end
    ]
    locs = [Y[d, n] + 6 * pseudo(d, n) for d in 1:D, n in axes(Y, 2)]
    precs = [3 + 4 * abs(pseudo(d + 10, n)) for d in 1:D, n in axes(Y, 2)]
    return locs, precs
end
# the parameters without the chart coordinates vx, vy (vx1, vy1, …), which params cannot give: an axis starts at its chart's center
without_chart(θ) = NamedTuple(k => v for (k, v) in pairs(θ) if first(string(k)) != 'v')
# θ with the fractions and the starting axes as params (start_params: each quantity at its value in θ), held (`fixed`) or with `priors` as named
function case_params(model, θ, starts; background=true, kwargs...)
    f = if background
        fractions(model)
    else
        Base.structdiff(fractions(model), NamedTuple{(:omega0,)})
    end
    return start_params(merge(without_chart(θ), f, axes_init(model, starts)); kwargs...)
end
# the problem of a fit at θ (`params` added to or replacing case_params), and its free parameters at θ, chart coordinates included
function problem(
    model,
    θ,
    starts,
    locs,
    precs;
    background=true,
    fixed=(),
    priors=(;),
    params=(;),
    spacing=SPACING,
    fov=FOV,
    kwargs...,
)
    p, u = fit_problem(
        model,
        locs,
        precs;
        params=merge(case_params(model, θ, starts; background, fixed, priors), params),
        spacing,
        fov_volume=fov^size(locs, 1),
        background,
        kwargs...,
    )
    chart = NamedTuple(k => v for (k, v) in pairs(θ) if first(string(k)) == 'v')
    return p,
    free_parameters(merge(full_parameters(u, p.parameter_map), chart), p.parameter_map)
end

# The likelihood of derivations/derivations.qmd with plain loops: per localization, the mean of the Gaussian densities over each component's points (variances precision² + σₖ², with σ[k] component k's blur, @eq-var-parts), the components weighted by their fractions w, mixed with a uniform background of density 1/V at fraction f0 (`nothing`: no background); minus the log posterior with the log prior `logprior`, per localization.
function reference_loss(locs, precs, Ys, w, σ; f0=nothing, V=1.0, logprior=0.0)
    D, N = size(locs)
    total = 0.0
    for n in 1:N
        v(d, k) = precs[d, n]^2 + σ[k]^2
        density(y, k) =
            prod(exp(-(locs[d, n] - y[d])^2 / (2v(d, k))) / sqrt(2π * v(d, k)) for d in 1:D)
        ps = sum(
            w[k] * mean(density(Y[:, m], k) for m in axes(Y, 2)) for (k, Y) in enumerate(Ys)
        )
        total += log(f0 === nothing ? ps : ps + f0 / V)
    end
    return -(total + logprior) / N
end

# The default priors as run_locmofit documents them: a log-normal most probable at 50 nm (median 50e nm), with logarithmic spread 1, on every ring's radius and cap's scale, Normal(1/√2, 0.3) on every cap's κ′, Normal(150, 75) on SpCapRing's z2, a half-normal with scale 20 nm on every blur, Dirichlet(2, 5, …, 5) on the fractions with a background and Dirichlet(5) on a composite's without, and flat otherwise.
function default_priors(model, background)
    K = model isa Composite ? length(model.components) : 1
    return merge(
        NamedTuple(k => LogNormal(log(50) + 1, 1) for k in names_of(model, (:r, :s))),
        NamedTuple(k => Normal(1 / sqrt(2), 0.3) for k in names_of(model, (:kappa,))),
        model == SpCapRing() ? (z2=Normal(150, 75),) : (;),
        NamedTuple(k => Normal(0, 20) for k in blur_names(model)),
        if background
            (fractions=Dirichlet(2, ntuple(_ -> 5, K)...),)
        elseif K > 1
            (fractions=Dirichlet(5),)
        else
            (;)
        end,
    )
end
# the names of a model's quantities among `of` (a ring's :r, a cap's :s and :kappa), with the component's number for a composite
names_of(::Ring, of) = filter(in(of), (:r,))
names_of(::SphericalCap, of) = filter(in(of), (:s, :kappa))
function names_of(c::Composite, of)
    return Tuple(
        Iterators.flatten(
            map(n -> Symbol(n, k), names_of(m, of)) for (k, m) in enumerate(c.components)
        ),
    )
end
# the names of a model's blurs: `sigma`, or one per component of a composite
function blur_names(model)
    return if model isa Composite
        ntuple(k -> Symbol(:sigma, k), length(model.components))
    else
        (:sigma,)
    end
end
blur_values(model, θ) = [θ[k] for k in blur_names(model)]
# Every kind of prior, replacing the defaults on the case's model: a normal density on the height (z, or z2 in component 1's frame), on κ′ and, centered at 0, on every blur; a log-normal on the sizes, and on every axis a Watson density or, on a composite's first axis, a Bingham density (on the second, a girdle).
function every_prior(model)
    composite = model isa Composite
    return merge(
        (composite ? (z2=Normal(70, 15),) : (z=Normal(2, 4),)),
        NamedTuple(k => LogNormal(log(40), 0.5) for k in names_of(model, (:r, :s))),
        NamedTuple(k => Normal(0.3, 0.2) for k in names_of(model, (:kappa,))),
        NamedTuple(k => Normal(0, 10) for k in blur_names(model)),
        if composite
            (
                axis1=Bingham(Watson(0.5, 1.0, 3.0), Watson(0.5 + π / 2, 1.0, -2.0)),
                axis2=Watson(0.1, -0.3, -2.0),
            )
        else
            (axis=Watson(0.5, 1.0, 3.0),)
        end,
    )
end
# The log prior of derivations/derivations.qmd (Priors on every parameter) with plain formulas, for the priors `priors` at the parameters θ: each density at its quantity, a size's magnitude, a cap's κ′ = sign(s)·sin(α/2), an axis by the independent construction `pose` (for component 2, in component 1's frame), the fractions.
function reference_log_prior(model, θ, starts, priors)
    total = 0.0
    for (name, prior) in pairs(priors)
        s = string(name)
        q = if name == :fractions
            all_fractions(model, θ, haskey(θ, :omega0))
        elseif startswith(s, "axis")
            k = s[5:end]
            pose(starts[k == "" ? 1 : parse(Int, k)], θ[Symbol(:vx, k)], θ[Symbol(:vy, k)])[
                :, 3
            ]
        elseif startswith(s, "kappa")
            sign(θ[Symbol(:s, s[6:end])]) * sin(θ[Symbol(:alpha, s[6:end])] / 2)
        elseif name == :sigma || s[1] in ('r', 's')
            abs(θ[name])
        else
            θ[name]
        end
        total += if prior isa Normal
            -(q - prior.mean)^2 / (2prior.sd^2)
        elseif prior isa LogNormal
            -log(q) - (log(q) - prior.mu)^2 / (2prior.sigma^2)
        elseif prior isa Watson
            prior.kappa * dot(direction(prior.theta, prior.phi), q)^2
        elseif prior isa Bingham
            sum(t.kappa * dot(direction(t.theta, t.phi), q)^2 for t in prior.terms)
        elseif prior isa Dirichlet
            sum((collect(prior.alpha) .- 1) .* log.(q))
        else
            0.0
        end
    end
    return total
end
# each component's points (first D rows), and the fractions softmax(ω₀, 0, ω₂, …) from the parameters: with a background, its fraction first
parts(p, θ, D) = [model_points(p.model, p.unit_model, θ)[1:D, r] for r in p.ranges]
function all_fractions(model, θ, background)
    ω = [
        background ? [θ.omega0] : []
        0.0
        if model isa Composite
            [θ[Symbol(:omega, k)] for k in 2:length(model.components)]
        else
            []
        end
    ]
    return exp.(ω) ./ sum(exp.(ω))
end

@testset "log-likelihood kernel" begin
    x = [10 * pseudo(i, j) for i in 1:3, j in 1:10]
    y = [10 * pseudo(i, j + 50) for i in 1:3, j in 1:20]
    s = [0.5 + abs(pseudo(i, j + 99)) for i in 1:3, j in 1:10]
    σ = 1.5
    # far from the origin (40 µm), single precision keeps each localization's log density: rounding the coordinates to Float32 moves each difference by at most u, one unit in the last place at 40 µm (0.004 nm), so the log density of each Gaussian errs by at most Σ_d (2|x_d - y_d|·u + u²)/(2v_d) (derivations/derivations.qmd), and the log of their mean by at most the largest of these, a few hundredths here; expanding the square would err by about ε·x²/v ≈ 20
    logp(T, shift) = [
        log_likelihood(
            T.(x[:, n:n] .+ shift),
            T.(s[:, n:n]),
            T.(y .+ shift),
            (1:20,),
            (T(σ),),
            (zero(T),),
            T(-Inf),
        ) for n in 1:10
    ]
    shift = 40_000.0
    u = eps(Float32(shift))
    bound = [
        maximum(
            sum((2abs(x[d, n] - y[d, m]) * u + u^2) / (2(s[d, n]^2 + σ^2)) for d in 1:3) for
            m in 1:20
        ) + 1e-4 for n in 1:10
    ]
    @test all(abs.(logp(Float32, shift) .- logp(Float64, 0.0)) .≤ bound)

    # the exponential the kernel uses is within one unit in the last place of the exact value, over the whole range where it is not subnormal; below that it is 0
    for (T, lo) in ((Float64, -708.0), (Float32, -87.0))
        xs = [T(lo * ((1 + pseudo(k, 7)) / 2)^2) for k in 1:20_000]
        @test all(x -> abs(exp_nonpositive(x) - T(exp(big(x)))) ≤ eps(T(exp(big(x)))), xs)
        @test exp_nonpositive(zero(T)) == 1 &&
            exp_nonpositive(T(-1000)) == 0 &&
            exp_nonpositive(T(-Inf)) == 0
    end

    # the gradient computed along with the value, against central differences: with respect to the points, each component's blur, the log fractions of two components and the log of the background's term, in 3D and 2D (where the points' third coordinate has no effect)
    ranges, logw, b = (1:8, 9:20), (log(0.24), log(0.56)), log(0.2) - 3log(30.0)
    σ = (1.5, 2.5)
    for D in (3, 2)
        f(y, σ, logw, b) = log_likelihood(x[1:D, :], s[1:D, :], y, ranges, σ, logw, b)
        ℓ, g = likelihood_pass(x[1:D, :], s[1:D, :], y, ranges, σ, logw, b, Val(true))
        @test ℓ ≈ f(y, σ, logw, b)
        h = 1e-6
        e(d, m) = [i == d && j == m ? h : 0.0 for i in 1:3, j in 1:20]
        @test g.points ≈ [
            (f(y + e(d, m), σ, logw, b) - f(y - e(d, m), σ, logw, b)) / 2h for
            d in 1:3, m in 1:20
        ] rtol = 1e-6
        @test g.σ[1] ≈ (f(y, σ .+ (h, 0), logw, b) - f(y, σ .- (h, 0), logw, b)) / 2h rtol =
            1e-6
        @test g.σ[2] ≈ (f(y, σ .+ (0, h), logw, b) - f(y, σ .- (0, h), logw, b)) / 2h rtol =
            1e-6
        @test g.logw[1] ≈ (f(y, σ, logw .+ (h, 0), b) - f(y, σ, logw .- (h, 0), b)) / 2h rtol =
            1e-6
        @test g.logw[2] ≈ (f(y, σ, logw .+ (0, h), b) - f(y, σ, logw .- (0, h), b)) / 2h rtol =
            1e-6
        @test g.b ≈ (f(y, σ, logw, b + h) - f(y, σ, logw, b - h)) / 2h rtol = 1e-6
    end
end

@testset "orientation chart" begin
    # at its center the chart gives the starting axis; elsewhere the pose of the independent construction above, also for a starting axis pointing down
    for start in ((0.4, 1.1), (0.0, 0.0), (Float64(π), 0.3), (2.0, -2.5)),
        (vx, vy) in ((0.0, 0.0), (0.3, -0.2), (-1.5, 2.0))

        R = chart_rotation(rotmat(start...), vx, vy)
        @test R ≈ pose(start, vx, vy)
    end
end

@testset "model points" begin
    (_, _, θ, starts) = CASES[1]
    X = model_points(Ring(), unit_model(Ring(), θ, starts; spacing=SPACING), θ)
    c, n = [θ.x, θ.y, θ.z], pose(starts[1], θ.vx, θ.vy)[:, 3]
    @test size(X, 2) == ceil(Int, 2π * θ.r / SPACING)
    @test all(≈(θ.r), norm.(eachcol(X .- c)))
    @test all(x -> abs(dot(x - c, n)) < 1e-9, eachcol(X))

    # the constant-area cap: on the sphere of radius s/κ′ through the apex, within the half-angle acos(1 - 2κ′²) of the axis; its points are uniform in depth below the apex, which on a sphere (the area of a zone is 2πR times its height) means uniform in area; bending the other way for κ′ < 0; and flat at κ′ = 0, with radius 2s
    for α in (1.1, -0.8)
        (_, _, θ, starts) = CASES[2]
        θ = merge(θ, (alpha=α,))
        X = model_points(
            SphericalCap(), unit_model(SphericalCap(), θ, starts; spacing=SPACING), θ
        )
        κ, apex, n = sin(θ.alpha / 2), [θ.x, θ.y, θ.z], pose(starts[1], θ.vx, θ.vy)[:, 3]
        R = θ.s / κ
        center = apex - R * n
        @test size(X, 2) == ceil(Int, 4π * θ.s^2 / SPACING^2)
        @test all(≈(abs(R)), norm.(eachcol(X .- center)))
        @test all(x -> 1 - 2κ^2 - 1e-9 ≤ dot(x - center, n) / R ≤ 1 + 1e-9, eachcol(X))
        depth = [dot(apex - x, n) * sign(κ) for x in eachcol(X)] ./ (2θ.s * abs(κ))      # 0 at the apex, 1 at the rim
        @test all(q -> abs(mean(depth .≤ q) - q) < 2 / size(X, 2), (0.25, 0.5, 0.75))
    end
    (_, _, θ, starts) = CASES[2]
    θ = merge(θ, (alpha=0.0,))
    X = model_points(
        SphericalCap(), unit_model(SphericalCap(), θ, starts; spacing=SPACING), θ
    )
    apex, n = [θ.x, θ.y, θ.z], pose(starts[1], θ.vx, θ.vy)[:, 3]
    @test all(x -> abs(dot(x - apex, n)) < 1e-9 && norm(x - apex) ≤ 2θ.s + 1e-9, eachcol(X))

    # ring 2 sits in ring 1's frame: centered at (x2, y2, z2), radius r2, its axis posed in that frame
    (_, _, θ, starts) = CASES[3]
    U = unit_model(DoubleRing(), θ, starts; spacing=SPACING)
    X = model_points(DoubleRing(), U, θ)
    n1 = size(U[1].points, 2)
    R1 = pose(starts[1], θ.vx1, θ.vy1)
    c1, c2 = [θ.x1, θ.y1, θ.z1], [θ.x1, θ.y1, θ.z1] + R1 * [θ.x2, θ.y2, θ.z2]
    a1, a2 = R1[:, 3], R1 * pose(starts[2], θ.vx2, θ.vy2)[:, 3]
    @test all(≈(θ.r1), norm.(eachcol(X[:, 1:n1] .- c1)))
    @test all(x -> abs(dot(x - c1, a1)) < 1e-9, eachcol(X[:, 1:n1]))
    @test all(≈(θ.r2), norm.(eachcol(X[:, (n1 + 1):end] .- c2)))
    @test all(x -> abs(dot(x - c2, a2)) < 1e-9, eachcol(X[:, (n1 + 1):end]))

    # the cap of SpCapRing: its apex at (x2, y2, z2) in the ring's frame, on the sphere of radius s2/κ′2
    (_, _, θ, starts) = CASES[4]
    U = unit_model(SpCapRing(), θ, starts; spacing=SPACING)
    X = model_points(SpCapRing(), U, θ)
    n1 = size(U[1].points, 2)
    R1 = pose(starts[1], θ.vx1, θ.vy1)
    c1 = [θ.x1, θ.y1, θ.z1]
    a2, ρ = R1 * pose(starts[2], θ.vx2, θ.vy2)[:, 3], θ.s2 / sin(θ.alpha2 / 2)
    center = c1 + R1 * [θ.x2, θ.y2, θ.z2] - ρ * a2
    @test all(≈(ρ), norm.(eachcol(X[:, (n1 + 1):end] .- center)))
    @test all(
        x -> 1 - 2sin(θ.alpha2 / 2)^2 - 1e-9 ≤ dot(x - center, a2) / ρ ≤ 1 + 1e-9,
        eachcol(X[:, (n1 + 1):end]),
    )
end

@testset "loss against a reference" begin
    # the posterior with its default priors, then with each default replaced and with every other quantity given a prior, each variant where it reaches code the others do not: the fractions' default by one alpha (with a background, where the default has one per fraction), by one alpha per fraction (on a composite, where they tell its components apart, which the default's equal alphas do not), flat sizes and blur, and every other quantity's prior (with a background: the log prior does not depend on it; flat sizes and blur also on the Ring without one, which leaves no prior at all); the log prior does not depend on D, so in 2D only the defaults
    for (_, model, θ, starts) in CASES, D in (3, 2), background in (true, false)
        composite = model isa Composite
        nfractions = background + (composite ? length(model.components) : 1)
        variants = if D == 2
            ((;),)
        else
            unique((
                (;),
                (background ? (fractions=Dirichlet(2.5),) : (;)),
                (composite ? (fractions=Dirichlet((1.5 .+ (1:nfractions))...),) : (;)),
                if background || model isa Ring
                    merge(
                        NamedTuple(k => Flat() for k in names_of(model, (:r, :s))),
                        NamedTuple(k => Flat() for k in blur_names(model)),
                    )
                else
                    (;)
                end,
                (background ? every_prior(model) : (;)),
            ))
        end
        locs, precs = test_data(model, θ, starts; D)
        for priors in variants
            p, u = problem(model, θ, starts, locs, precs; background, priors)
            θp = full_parameters(u, p.parameter_map)
            used = merge(default_priors(model, background), priors)
            f = all_fractions(model, θp, background)
            @test loss(u, p) ≈ reference_loss(
                locs,
                precs,
                parts(p, θp, D),
                background ? f[2:end] : f,
                blur_values(model, θp);
                f0=background ? f[1] : nothing,
                V=FOV^D,
                logprior=reference_log_prior(model, θp, starts, used),
            ) rtol = 1e-10
        end
    end
end

@testset "the fraction prior's optimum" begin
    # two rings 2 µm apart along their axis, n₁ and n₂ localizations exactly on them, no background: every localization comes from its own ring (q = 0 or 1 in derivations/derivations.qmd, @eq-shares), so the share that maximizes the posterior is (n₂ + α - 1)/(n + 2(α - 1)) (@eq-share-map), n₂/n for the flat Dirichlet(1), whose term is 0 (Dirichlet(1) rather than Flat() reuses the compiled loss). The fits also check what a fit without a background returns
    n1, n2, r = 30, 10, 50.0
    ring(n, z) = reduce(
        hcat,
        [[r * cos(2π * (j - 0.5) / n), r * sin(2π * (j - 0.5) / n), z] for j in 1:n],
    )
    locs = hcat(ring(n1, 0.0), ring(n2, 2000.0))
    precs = fill(5.0, size(locs))
    θ = (
        x1=0.0,
        y1=0.0,
        z1=0.0,
        r1=r,
        theta1=0.0,
        phi1=0.0,
        x2=0.0,
        y2=0.0,
        z2=2000.0,
        r2=r,
        theta2=0.0,
        phi2=0.0,
        sigma1=1.0,
        sigma2=1.0,
    )
    for α in (5.0, 1.0)
        fit = run_locmofit(
            DoubleRing(),
            locs,
            precs;
            params=merge(
                start_params(θ; fixed=keys(start_params(θ))),
                (fractions=ParamToFit(Dirichlet(α)),),
            ),
            background=false,
            tol=1e-10,
        )
        @test fit.weights[2] ≈ (n2 + α - 1) / (n1 + n2 + 2(α - 1)) rtol = 1e-6
        α == 1 && @test !haskey(fit.parameters, :omega0) &&
            fit.signal_fraction === nothing &&
            isfinite(fit.loss)
    end
end

@testset "changing the length unit" begin
    # every length divided by L (positions, radii, scales, the blur, the spacing, the log-normal priors' medians, the blur prior's scale and SpCapRing's normal density on z2): the posterior's geometry is the same, and the loss (minus the log posterior per localization) drops by (D + J/N)·log L exactly, with J log-normal priors (derivations/derivations.qmd, @eq-units-priors); the normal densities on the blur and on z2 keep their values. On the cap and the cap with a ring, whose terms include those of the ring and the double ring
    L = 2.5
    scaled(θ) = NamedTuple{keys(θ)}(
        Tuple(
            first(string(k)) in ('x', 'y', 'z', 'r', 's') ? v / L : v for
            (k, v) in pairs(θ)
        ),
    )
    for (_, model, θ, starts) in CASES[[2, 4]], D in (3, 2)
        locs, precs = test_data(model, θ, starts; D)
        p, u = problem(model, θ, starts, locs, precs)
        sizes = names_of(model, (:r, :s))
        pL, uL = problem(
            model,
            scaled(θ),
            starts,
            locs ./ L,
            precs ./ L;
            priors=merge(
                NamedTuple(k => LogNormal(log(50 / L) + 1, 1) for k in sizes),
                NamedTuple(k => Normal(0, 20 / L) for k in blur_names(model)),
                model == SpCapRing() ? (z2=Normal(150 / L, 75 / L),) : (;),
            ),
            spacing=SPACING / L,
            fov=FOV / L,
        )
        N = size(locs, 2)
        @test loss(uL, pL) ≈ loss(u, p) - (D + length(sizes) / N) * log(L) rtol = 1e-10
    end
end

@testset "priors" begin
    # where the likelihood does not depend on a quantity, the fit ends at its prior's mode (derivations/derivations.qmd, Priors on every parameter): the cap of a SpCapRing whose fraction is held at 10⁻²⁰, fitted to a ring's localizations with a background, so that the cap's density is negligible next to the background's: its height z2 at the normal's mean, its scale at the log-normal's mode exp(μ - σ²), its κ′ at the normal's mean, and its axis along ±d under a Bingham density that holds it near the plane perpendicular to ν = (θ, ϕ) = (0.5 + π/2, 1) (κ = −5) and pulls it toward d = (0.5, 1), which is perpendicular to ν, within that plane (κ = 2): d is the eigenvector of A with the largest eigenvalue, 2, against 0 and −5
    (_, model, θ, starts) = CASES[1]

    ring = (x1=3.0, y1=-2.0, z1=5.0, r1=40.0, theta1=0.4, phi1=1.1)
    locs, precs = test_data(
        Ring(), (x=3.0, y=-2.0, z=5.0, r=40.0, vx=0.0, vy=0.0, sigma=2.0), ((0.4, 1.1),)
    )
    start = merge(
        ring,
        (x2=0.0, y2=0.0, z2=85.0, s2=30.0, alpha2=π / 3, theta2=0.2, phi2=-0.7),
        (sigma1=2.0, sigma2=2.0),
    )
    free = (:z2, :s2, :kappa2, :axis2)
    params = merge(
        start_params(
            start; fixed=Tuple(k for k in keys(start_params(start)) if !(k in free))
        ),
        (fractions=ParamToFit((0.2, 0.8, 1e-20), Fixed()),),
    )
    priors = (
        z2=Normal(70, 5),
        s2=LogNormal(log(40), 0.5),
        kappa2=Normal(0.3, 0.2),
        axis2=Bingham(Watson(0.5 + π / 2, 1.0, -5.0), Watson(0.5, 1.0, 2.0)),
    )
    params = merge(
        params, NamedTuple(k => ParamToFit(params[k].value, priors[k]) for k in free)
    )
    fit = run_locmofit(SpCapRing(), locs, precs; params, spacing=SPACING, tol=1e-10)
    θf = fit.parameters
    @test θf.z2 ≈ 70 rtol = 1e-8
    @test abs(θf.s2) ≈ 40exp(-0.5^2) rtol = 1e-8
    @test sign(θf.s2) * sin(θf.alpha2 / 2) ≈ 0.3 rtol = 1e-8
    @test abs(dot(pose((0.2, -0.7), θf.vx2, θf.vy2)[:, 3], direction(0.5, 1.0))) ≈ 1 rtol =
        1e-10
    @test map(c -> c.sigma, fit.components) == (2.0, 2.0)               # each component's fixed blur

    # what params accepts
    locs, precs = test_data(model, θ, starts)
    @test_throws ArgumentError fit_problem(
        Ring(), locs, precs; params=(r2=ParamToFit(1.0),)
    )       # not a quantity of the model
    @test_throws ArgumentError fit_problem(Ring(), locs, precs; params=(r=50.0,))                  # not a ParamToFit
    @test_throws ArgumentError fit_problem(
        Ring(), locs, precs; params=(x=ParamToFit(LogNormal(0, 1)),)
    )     # a log-normal fits sizes only
    @test_throws ArgumentError fit_problem(
        Ring(), locs, precs; params=(r=ParamToFit(Watson(0, 0, 1)),)
    )    # a Watson density fits axes only
    @test_throws ArgumentError fit_problem(
        Ring(), locs, precs; params=(r=ParamToFit(Bingham(Watson(0, 0, 1))),)
    )    # and so does a Bingham density
    @test_throws ArgumentError fit_problem(
        Ring(), locs, precs; params=(axis=ParamToFit(Normal(0, 1)),)
    )
    @test_throws ArgumentError fit_problem(
        Ring(), locs, precs; params=(fractions=ParamToFit(Normal(0, 1)),)
    )
    @test_throws ArgumentError fit_problem(
        Ring(), locs, precs; background=false, params=(fractions=ParamToFit((1.0,)),)
    )   # no fractions for one component without a background
    @test_throws ArgumentError fit_problem(
        Ring(), locs, precs; params=(fractions=ParamToFit((0.0, 1.0)),)
    )   # not positive
    @test_throws ArgumentError fit_problem(
        DoubleRing(), locs, precs; params=(fractions=ParamToFit(Dirichlet(2, 5)),)
    )   # an alpha for each of the three fractions
    @test_throws ArgumentError fit_problem(
        SphericalCap(), locs, precs; params=(kappa=ParamToFit(1.0),)
    )
    @test_throws ArgumentError fit_problem(
        Ring(), locs, precs; params=(axis=ParamToFit(0.3),)
    )   # an axis is (theta, phi)
    @test_throws ArgumentError fit_problem(
        DoubleRing(), locs, precs; params=(fractions=ParamToFit((0.5, 0.5)),)
    )   # three fractions with a background
    @test_throws ArgumentError fit_problem(
        DoubleRing(), locs, precs; params=(r2=ParamToFit(Tied(:z1)),)
    )   # a size tied to a position
    @test_throws ArgumentError fit_problem(
        DoubleRing(), locs, precs; params=(r2=ParamToFit(Tied(:r3)),)
    )
    @test_throws ArgumentError fit_problem(
        DoubleRing(), locs, precs; params=(axis2=ParamToFit(Tied(:axis1)),)
    )
    @test_throws ArgumentError Normal(0, 0)
    @test_throws ArgumentError LogNormal(0, -1)
    @test_throws ArgumentError Dirichlet(0.5)
    @test_throws ArgumentError Dirichlet(2, 0.5)
    @test_throws ArgumentError Dirichlet()
    @test_throws ArgumentError Bingham()
end

@testset "composites" begin
    # names: each component's own names with its number appended, one shared blur, and the weights
    c = Composite(SphericalCap(), Ring(); defaults=(z2=30,))
    θ = default_parameters(c, Float64)
    @test keys(θ) == (
        :x1,
        :y1,
        :z1,
        :s1,
        :alpha1,
        :vx1,
        :vy1,
        :sigma1,
        :x2,
        :y2,
        :z2,
        :r2,
        :vx2,
        :vy2,
        :sigma2,
        :omega2,
    )
    @test θ.s1 == default_parameters(SphericalCap(), Float64).s &&
        θ.r2 == 50.0 &&
        θ.z2 == 30.0 &&
        θ.omega2 == 0
    @test keys(default_parameters(Composite(Ring(), Ring(), Ring()), Float64))[(end - 2):end] ==
        (:sigma3, :omega2, :omega3)
    # a composite's own priors replace the defaults of the quantities they name, and name only its quantities
    table = Dict(
        LocMoFit.quantities(Composite(Ring(), Ring(); priors=(z2=Normal(5, 2),)), true)
    )
    @test table[:z2][2] == Normal(5, 2) && table[:z1][2] == Flat()
    @test_throws ArgumentError LocMoFit.quantities(
        Composite(Ring(), Ring(); priors=(z3=Normal(5, 2),)), true
    )
    # with component 1 at the origin and unrotated, each component's points are its own model's points
    θ = merge(θ, (vx2=0.3, vy2=-0.1, x2=5.0))
    starts = ((0.0, 0.0), (0.5, 1.0))
    U = unit_model(c, θ, starts; spacing=SPACING)
    X = model_points(c, U, θ)
    cap_alone = model_points(
        SphericalCap(), U[1], (x=0.0, y=0.0, z=0.0, s=θ.s1, alpha=θ.alpha1, vx=0.0, vy=0.0)
    )
    ring_alone = model_points(Ring(), U[2], (x=5.0, y=0.0, z=30.0, r=θ.r2, vx=0.3, vy=-0.1))
    @test X ≈ hcat(cap_alone, ring_alone)
    # the world-frame summary of each component
    comps = LocMoFit.components(c, U, θ)
    @test comps[2].position ≈ [5.0, 0.0, 30.0] &&
        comps[2].axis ≈ pose(starts[2], 0.3, -0.1)[:, 3] &&
        comps[2].r == 50.0
end

@testset "fixing" begin
    (_, model, θ, starts) = CASES[1]
    locs, precs = test_data(model, θ, starts)
    m = ParameterMap(θ, (:z, :sigma))
    u = free_parameters(θ, m)
    @test propertynames(u) == (:x, :y, :r, :vx, :vy)
    @test full_parameters(u, m) == θ
    u[:r] = 45.0
    @test full_parameters(u, m) == merge(θ, (r=45.0,))
    # held at the same values, the loss is that of the free fit, whose priors on z and σ are flat (a held quantity's prior is a point mass, with no term in the loss)
    pf, uf = problem(model, θ, starts, locs, precs; fixed=(:z, :sigma))
    uf[:r] = 45.0
    @test loss(uf, pf) ≈ loss(
        problem(model, merge(θ, (r=45.0,)), starts, locs, precs)[2],
        problem(model, θ, starts, locs, precs; priors=(sigma=Flat(),))[1],
    )
    @test_throws ArgumentError ParameterMap(θ, (:w,))
    @test_throws ArgumentError ParameterMap(θ, keys(θ))
end

@testset "ties" begin
    (_, model, θ) = CASES[3]
    m = ParameterMap(θ, (:sigma1, :sigma2), (:r2 => :r1,))
    u = free_parameters(θ, m)
    @test !(:r2 in propertynames(u)) && !(:sigma1 in propertynames(u))
    @test full_parameters(u, m) == merge(θ, (r2=θ.r1,))        # the target takes the source's value
    u[:r1] = 47.0
    @test full_parameters(u, m).r2 == 47.0
    # tied to a fixed parameter: fixed at its value; ties chain
    mf = ParameterMap(θ, (:r1,), (:r2 => :r1,))
    @test full_parameters(free_parameters(θ, mf), mf).r2 == θ.r1
    mc = ParameterMap(θ, (), (:r2 => :r1, :z2 => :r2))
    @test full_parameters(free_parameters(θ, mc), mc).z2 == θ.r1
    @test_throws ArgumentError ParameterMap(θ, (), (:r2 => :w,))             # unknown
    @test_throws ArgumentError ParameterMap(θ, (), (:r2 => :r1, :r2 => :x1))  # tied twice
    @test_throws ArgumentError ParameterMap(θ, (:r2,), (:r2 => :r1,))         # fixed and tied
    @test_throws ArgumentError ParameterMap(θ, (), (:r2 => :r1, :r1 => :r2))  # a cycle
    # one blur for both rings, σ2 tied to σ1: the loss is the reference likelihood with σ1 for both (@eq-var-parts with σ₂ = σ₁), and its log prior has one blur term, since a tied quantity's prior is a point mass
    (_, model, θ, starts) = CASES[3]
    locs, precs = test_data(model, θ, starts)
    p, u = problem(
        model, θ, starts, locs, precs; params=(sigma2=ParamToFit(Tied(:sigma1)),)
    )
    θp = full_parameters(u, p.parameter_map)
    @test !(:sigma2 in propertynames(u)) && θp.sigma2 == θp.sigma1 == θ.sigma1
    f = all_fractions(model, θp, true)
    priors = Base.structdiff(default_priors(model, true), NamedTuple{(:sigma2,)})
    @test loss(u, p) ≈ reference_loss(
        locs,
        precs,
        parts(p, θp, 3),
        f[2:end],
        (θ.sigma1, θ.sigma1);
        f0=f[1],
        V=FOV^3,
        logprior=reference_log_prior(model, θp, starts, priors),
    ) rtol = 1e-10
end

@testset "gradient" begin
    # Enzyme's gradient of the loss (through the rule for the log-likelihood) against central differences, for every model with the background and the weights (the ring as a component of the composites): SphericalCap and SpCapRing with the default priors and every other kind of prior; DoubleRing with its radii tied and its second axis held, and once without a background; SpCapRing also in 2D
    for (_, model, θ, starts, kwargs, D) in (
        (CASES[3]..., (fixed=(:axis2,), params=(r2=ParamToFit(Tied(:r1)),)), 3),
        (CASES[3]..., (background=false,), 3),
        (CASES[4]..., (;), 2),
        (CASES[2]..., (priors=every_prior(CASES[2][2]),), 3),
        (CASES[4]..., (priors=every_prior(CASES[4][2]),), 3),
    )
        locs, precs = test_data(model, θ, starts; D)
        p, u = problem(model, θ, starts, locs, precs; kwargs...)
        du = zero(u)
        Enzyme.autodiff(
            Enzyme.Reverse, loss, Enzyme.Active, Enzyme.Duplicated(u, du), Enzyme.Const(p)
        )
        fd = map(eachindex(u)) do i
            h = 1e-6 * max(1, abs(u[i]))
            up, um = copy(u), copy(u)
            up[i] += h
            um[i] -= h
            (loss(up, p) - loss(um, p)) / 2h
        end
        @test du ≈ fd rtol = 1e-5
    end
end

@testset "run_locmofit" begin
    (_, model, θ, starts) = CASES[1]
    locs, precs = test_data(model, θ, starts; every=3)
    init = merge(
        without_chart(θ), (x=0.0, z=0.0, r=30.0, sigma=1.0), axes_init(model, starts)
    )
    r = run_locmofit("Ring", locs, precs; params=start_params(init), spacing=SPACING)
    @test r.history === nothing
    @test 0 < r.signal_fraction < 1 &&
        r.signal_fraction ≈ 1 / (1 + exp(r.parameters.omega0))
    @test r.components[1].axis ≈
        chart_rotation(r.unit_model.chart, r.parameters.vx, r.parameters.vy)[:, 3]
    @test r.components[1].axis ≈ direction(r.components[1].theta, r.components[1].phi)
    p0, u0 = fit_problem(Ring(), locs, precs; params=start_params(init), spacing=SPACING)
    @test r.loss < loss(u0, p0)
    @test r.unit_model.points == unit_points(model, init; spacing=SPACING)   # not changed by the fit
    @test r.model_points ≈ model_points(model, r.unit_model, r.parameters)

    h = run_locmofit(
        "Ring", locs, precs; params=start_params(init), spacing=SPACING, history=true
    )
    @test h.parameters == r.parameters
    @test length(h.history.losses) == length(h.history.parameters) > 1

    # a tie holds throughout, and the unit points are built with it; a composite can be passed as a model
    (_, model, θ, starts) = CASES[3]
    locs, precs = test_data(model, θ, starts)
    t = run_locmofit(
        Composite(Ring(), Ring()),
        locs,
        precs;
        params=merge(case_params(model, θ, starts), (r2=ParamToFit(Tied(:r1)),)),
        spacing=SPACING,
        max_iter=20,
    )
    @test t.parameters.r2 == t.parameters.r1
    @test size(t.unit_model[2].points) == size(t.unit_model[1].points)

    # params_from on a fit's result (component 2 off component 1's axis): the next fit starts at its structure, without its tie
    q = params_from(t)
    @test all(e -> e.prior === nothing, values(q))
    p1, u1 = fit_problem(DoubleRing(), locs, precs; params=q, spacing=SPACING)
    θ1 = full_parameters(u1, p1.parameter_map)
    for (a, b) in zip(LocMoFit.components(DoubleRing(), p1.unit_model, θ1), t.components)
        @test a.position ≈ b.position && a.axis ≈ b.axis && a.r ≈ b.r && a.sigma ≈ b.sigma
    end
end

@testset "params_from" begin
    # a result at known parameters, built by fit_problem: the case's cap above a ring, with its axes off their charts' centers, the cap curved the other way (α < 0) and a negative blur (the loss sees only its square)
    (_, model, θ, starts) = CASES[4]
    locs, precs = test_data(model, θ, starts)
    p, u = problem(model, θ, starts, locs, precs)
    θf = merge(full_parameters(u, p.parameter_map), (alpha2=-1.0, sigma2=-3.5))
    f = (parameters=θf, model=model, unit_model=p.unit_model)
    fitted = LocMoFit.components(model, p.unit_model, θf)
    q = params_from(f)
    # a fit from it starts at the same structure (components, in the world frame, are computed without the quantities) and fractions
    p1, u1 = fit_problem(model, locs, precs; params=q, spacing=SPACING)
    θ1 = full_parameters(u1, p1.parameter_map)
    start = LocMoFit.components(model, p1.unit_model, θ1)
    for (a, b) in zip(start, fitted)
        @test a.position ≈ b.position && a.axis ≈ b.axis && a.sigma ≈ b.sigma
    end
    @test start[1].r ≈ fitted[1].r
    @test start[2].s ≈ fitted[2].s && start[2].kappa ≈ fitted[2].kappa ≈ sin(-1.0 / 2)
    @test [θ1.omega0, θ1.omega2] ≈ [θf.omega0, θf.omega2]
    # a whole sphere (κ′ = 1) starts just inside the range a starting κ′ may take
    whole = merge(f, (parameters=merge(θf, (alpha2=π,)),))
    @test params_from(whole).kappa2.value == prevfloat(1.0)
    # an entry with a value replaces the fitted one; one with only a prior keeps the fitted value under that prior
    S = LogNormal(3.4, 0.2)
    g = params_from(
        f, (s2=ParamToFit(30.0, Fixed()), z2=ParamToFit(S), x2=ParamToFit(Fixed()))
    )
    @test g.s2.value == 30.0 && g.s2.prior isa Fixed
    @test g.z2.value == q.z2.value && g.z2.prior === S
    @test g.x2.value == q.x2.value && g.x2.prior isa Fixed
    rest = (s2=0, z2=0, x2=0)
    @test Base.structdiff(g, rest) == Base.structdiff(q, rest)
    # unknown names and entries that are not a ParamToFit throw
    @test_throws ArgumentError params_from(f, (r=ParamToFit(30.0),))
    @test_throws ArgumentError params_from(f, (s2=30.0,))
end

@testset "structures" begin
    # a yeast endocytic site is its two stages written out: a cap above a ring seen from the side in 2D, along an axis in the image plane; stage 1 from the estimate with the cap held as a 40 nm half-sphere and the blurs tied, stage 2 from stage 1's fit with everything free; in both the axis under the Bingham density about the given axis, the cap coaxial, its size under the log-normal (YeastEndocyticSite's docstring)
    (_, model, θ, _) = CASES[4]
    axis = (π / 2, 1.1)
    θ = merge(θ, (vx1=0.0, vy1=0.0, x2=0.0, y2=0.0, z2=120.0, vx2=0.0, vy2=0.0))
    locs, precs = test_data(model, θ, (axis, (0.0, 0.0)); D=2)
    s, κ = 40 / sqrt(2), 1 / sqrt(2)
    prior = Bingham(Watson(0.0, 0.0, -1e3), Watson(axis..., 1 / (2 * deg2rad(25)^2)))
    coaxial = (
        x2=ParamToFit(0.0, Fixed()),
        y2=ParamToFit(0.0, Fixed()),
        axis2=ParamToFit((0.0, 0.0), Fixed()),
    )
    by_hand(params) = run_locmofit(
        SpCapRing(), locs, precs; params, point_params=(r1=50.0, s2=s), spacing=SPACING
    )
    f1 = by_hand(
        merge(
            (axis1=ParamToFit(axis, prior),),
            coaxial,
            (
                s2=ParamToFit(s, Fixed()),
                kappa2=ParamToFit(κ, Fixed()),
                sigma2=ParamToFit(Tied(:sigma1)),
            ),
        ),
    )
    f2 = by_hand(
        params_from(
            f1,
            merge(
                (axis1=ParamToFit(prior),),
                coaxial,
                (s2=ParamToFit(LogNormal(log(s) + 0.2^2, 0.2)),),
            ),
        ),
    )
    site = run_locmofit(YeastEndocyticSite(), locs, precs; axis, spacing=SPACING)
    @test length(site.stages) == 2
    @test site.stages[1].parameters == f1.parameters
    @test site.parameters == site.stages[2].parameters == f2.parameters
    @test site.stages[1].parameters.s2 == s && site.stages[1].components[2].kappa ≈ κ
    @test site.stages[1].parameters.sigma2 == site.stages[1].parameters.sigma1
    @test site.parameters.x2 == site.parameters.y2 == 0
    # its name, as a model's; what it refuses: 3D, an axis out of the image plane, params of its own
    @test LocMoFit.build_model("YeastEndocyticSite") isa Structure
    @test_throws ArgumentError run_locmofit(
        YeastEndocyticSite(), vcat(locs, locs[1:1, :]), vcat(precs, precs[1:1, :]); axis
    )
    @test_throws ArgumentError run_locmofit(
        YeastEndocyticSite(), locs, precs; axis=(1.0, 0.0)
    )
    @test_throws ArgumentError run_locmofit(
        YeastEndocyticSite(), locs, precs; axis, params=(r1=ParamToFit(50.0),)
    )
end

@testset "point_params" begin
    # the number of points comes from point_params (ceil(2πr/spacing) for a ring, ceil(4πs²/spacing²) for a cap); the starting values from params, held or not
    (_, model, θ, starts) = CASES[1]
    locs, precs = test_data(model, θ, starts; every=3)
    npoints(p) =
        map(u -> size(u.points, 2), p.unit_model isa Tuple ? p.unit_model : (p.unit_model,))
    p80, u80 = fit_problem(Ring(), locs, precs; params=(r=ParamToFit(80.0),), spacing=3.0)
    p50, u50 = fit_problem(
        Ring(),
        locs,
        precs;
        params=(r=ParamToFit(80.0),),
        point_params=(r=50.0,),
        spacing=3.0,
    )
    @test npoints(p80) == (ceil(Int, 2π * 80 / 3),)
    @test npoints(p50) == (ceil(Int, 2π * 50 / 3),)
    @test u50 == u80 && u50.r == 80
    pf, uf = fit_problem(
        Ring(),
        locs,
        precs;
        params=(r=ParamToFit(80.0, Fixed()),),
        point_params=(r=50.0,),
        spacing=3.0,
    )
    @test npoints(pf) == (ceil(Int, 2π * 50 / 3),) &&
        full_parameters(uf, pf.parameter_map).r == 80
    pc, _ = fit_problem(SphericalCap(), locs, precs; point_params=(s=30.0,), spacing=3.0)
    @test npoints(pc) == (ceil(Int, 4π * 30^2 / 3^2),)
    # with a tie, the target's points follow the source's value
    pd, ud = fit_problem(
        DoubleRing(),
        locs,
        precs;
        params=(r1=ParamToFit(70.0), r2=ParamToFit(Tied(:r1))),
        point_params=(r1=40.0,),
        spacing=3.0,
    )
    @test npoints(pd) == (ceil(Int, 2π * 40 / 3), ceil(Int, 2π * 40 / 3)) && ud.r1 == 70
end

@testset "starting values from the data" begin
    # derivations/derivations.qmd, Starting values from the data: noise-free points with isotropic precisions, so that the expected values follow from the geometry
    estimate_start = LocMoFit.estimate_start
    n, c = direction(0.4, 1.1), [3.0, -2.0, 5.0]
    R = rotation(0.4, 1.1)                          # turns z to n
    angle_of(e, k="") = direction(e[Symbol(:theta, k)], e[Symbol(:phi, k)])

    # a ring: its center is the mean, its axis the eigenvector with the smallest eigenvalue, its radius every point's distance from the axis
    ring = R * (40 .* LocMoFit.unit_ring(Float64, 120)) .+ c
    e = estimate_start(Ring(), ring, fill(2.0, size(ring)), nothing)
    @test [e.x, e.y, e.z] ≈ c && e.r ≈ 40 && angle_of(e) ≈ n

    # a cap, each point with its mirror image through the axis: the axis is exact and the apex lies on it; flat, the apex is the center and s² is the true s² less half the summed precision variance (here 3·1²), since the mean squared distance from the apex is 2s²
    U = LocMoFit.unit_cap(Float64, 400)
    U = hcat(U, [-U[1:2, :]; U[3:3, :]])
    for α in (0.0, 1.0)
        cap = R * LocMoFit.local_points(SphericalCap(), U, (s=30.0, alpha=α)) .+ c
        e = estimate_start(SphericalCap(), cap, fill(1.0, size(cap)), nothing)
        @test angle_of(e) ≈ n                       # κ′ ≥ 0, as the true cap's
        @test norm(cross([e.x, e.y, e.z] - c, n)) < 1e-9
        α == 0 &&
            @test [e.x, e.y, e.z] ≈ c && e.s ≈ sqrt(30^2 - 3 / 2) && abs(e.alpha) < 1e-9
    end

    # the two scores against loops over the derivation's formulas, on scattered localizations
    locs = [
        10 * pseudo(d, i) + (d == 3 ? 30 * sign(pseudo(9, i)) : 0) for d in 1:3, i in 1:40
    ]
    precs = [2 + abs(pseudo(d + 20, i)) for d in 1:3, i in 1:40]
    f = LocMoFit.site_frame(locs, precs)
    s = LocMoFit.AxisScores(f)
    m = normalize([0.2, -0.1, 1.0])
    LocMoFit.score!(s, (Ring(), Ring()), m)
    G = s.order[1:(s.nlow)]
    w = [dot(f.rel[:, i], m) for i in G]
    ρ = [sqrt(norm(f.rel[:, i])^2 - dot(f.rel[:, i], m)^2) for i in G]
    along = [sum(f.var[:, i] .* m .^ 2) for i in G]
    across = [(sum(f.var[:, i]) - a) / 2 for (i, a) in zip(G, along)]
    cw = f.c[G]
    mean_w(x) = sum(cw .* x) / sum(cw)
    @test LocMoFit.part_score(Ring(), s, G) ≈
        sum(cw .* ((ρ .- mean_w(ρ)) .^ 2 .+ (w .- mean_w(w)) .^ 2 .- across .- along))
    A = sqrt.(cw) .* [ones(length(G)) ρ .^ 2]
    ab = A \ (sqrt.(cw) .* w)
    @test LocMoFit.part_score(SphericalCap(), s, G) ≈
        sum(cw .* ((w .- ab[1] .- ab[2] .* ρ .^ 2) .^ 2 .- along))

    # two coaxial rings far apart compared with their radius (r = 35, d = 65 nm), along one of the coarse candidate axes: there both groups are circles around it, so its score is the lowest and the search returns it exactly, and each ring's start is exact
    a = LocMoFit.hemisphere(LocMoFit.START_COARSE)[:, 30]
    Ra = minrot(a)
    unit = 35 .* LocMoFit.unit_ring(Float64, 60)
    two = hcat(Ra * unit .+ (c - 32.5a), Ra * unit .+ (c + 32.5a))
    e = estimate_start(DoubleRing(), two, fill(2.0, size(two)), nothing)
    @test angle_of(e, 1) ≈ a
    @test [e.x1, e.y1, e.z1] ≈ c - 32.5a && e.r1 ≈ 35 && e.r2 ≈ 35
    @test e.z2 ≈ 65 && abs(e.omega2) < 1e-12

    # fit_problem: given values are kept, held ones not given keep their defaults, a tie's target follows its source, and the rest is estimated
    p, u = fit_problem(
        DoubleRing(),
        two,
        fill(2.0, size(two));
        params=(r1=ParamToFit(50.0), z1=ParamToFit(Fixed()), r2=ParamToFit(Tied(:r1))),
    )
    θ = full_parameters(u, p.parameter_map)
    @test θ.r1 == 50 && θ.r2 == 50 && θ.z1 == 0
    @test [θ.x1, θ.y1] ≈ (c - 32.5a)[1:2] && θ.z2 ≈ 65
    @test p.unit_model[1].chart[:, 3] ≈ a
    # a starting axis given is used
    p, _ = fit_problem(
        DoubleRing(), two, fill(2.0, size(two)); params=(axis1=ParamToFit((0.0, 0.0)),)
    )
    @test p.unit_model[1].chart[:, 3] ≈ [0, 0, 1]
    # in 2D only the position is estimated
    p, u = fit_problem(Ring(), ring[1:2, :], fill(2.0, 2, size(ring, 2)))
    θ = full_parameters(u, p.parameter_map)
    @test [θ.x, θ.y] ≈ c[1:2] &&
        θ.z == 0 &&
        θ.r == 50 &&
        p.unit_model.chart[:, 3] ≈ [0, 0, 1]
    # start_names lists what estimate_start gives, so that fit_problem can skip it when all of them are given; in 2D with an axis in the image plane, everything but the height
    for m in (
            Ring(),
            SphericalCap(),
            DoubleRing(),
            SpCapRing(),
            Composite(SphericalCap(), Ring()),
            Composite(Ring(), Ring(), Ring()),
        ),
        (D, axis) in ((3, nothing), (2, nothing), (2, direction(π / 2, 1.1)))

        @test keys(estimate_start(m, locs[1:D, :], precs[1:D, :], axis)) ==
            LocMoFit.start_names(m, D, axis)
    end

    # a 2D side view along an axis in the image plane (derivations/derivations.qmd, A side view in 2D), on noise-free points with precisions of 10⁻³ nm, whose variances the estimate subtracts and which are negligible here: a ring's center, a cap's apex, sizes and curvature, and the distance between two parts follow exactly from the moments, up to the sampling of the cap (depths at the midpoints of J = 200 equal intervals of [0, 2], each at 8 equally spaced azimuths, so that the mean of cos²φ is exactly 1/2 and the variance of the depths 1/3 − (2/J)²/12, 2.5·10⁻⁵ of it: rtol = 10⁻⁴). The shapes are chosen so that site_frame keeps every point (checked), which keeps the sampling symmetric
    ns = direction(π / 2, 1.1)
    Rs = rotation(π / 2, 1.1)                       # turns z to ns
    tiny(X) = fill(1e-3, size(X))
    J, A = 200, 8
    Ucap = reduce(
        hcat,
        [
            [cos(2π * a / A), sin(2π * a / A), (j + 0.5) * 2 / J] for j in 0:(J - 1) for
            a in 0:(A - 1)
        ],
    )
    side(X) = X[1:2, :]
    kept_all(X) = length(LocMoFit.site_frame(X, tiny(X)).c) == size(X, 2)
    sring = side(Rs * (40 .* LocMoFit.unit_ring(Float64, 120)) .+ c)
    e = estimate_start(Ring(), sring, tiny(sring), ns)
    @test kept_all(sring) && [e.x, e.y] ≈ c[1:2] && e.r ≈ 40 && angle_of(e) ≈ ns
    scap = side(Rs * LocMoFit.local_points(SphericalCap(), Ucap, (s=30.0, alpha=2.0)) .+ c)
    e = estimate_start(SphericalCap(), scap, tiny(scap), ns)
    @test kept_all(scap) && isapprox([e.x, e.y], c[1:2]; atol=1e-4 * 30)
    @test isapprox(e.s, 30; rtol=1e-4) && isapprox(sin(e.alpha / 2), sin(1.0); rtol=1e-4)
    # a cap of κ′ ≥ 0 above a ring with as many points, 100 nm from it along ns: component 1 the lower group, the cap's apex at the top of its heights
    c1 = c - 50ns
    both = side(
        hcat(
            Rs * (50 .* LocMoFit.unit_ring(Float64, J * A)) .+ c1,
            Rs * LocMoFit.local_points(SphericalCap(), Ucap, (s=30.0, alpha=1.0)) .+
            (c1 + 100ns),
        ),
    )
    e = estimate_start(SpCapRing(), both, tiny(both), ns)
    @test kept_all(both) && isapprox([e.x1, e.y1], c1[1:2]; atol=1e-4 * 100) && e.r1 ≈ 50
    @test isapprox(e.z2, 100; rtol=1e-4) && isapprox(e.s2, 30; rtol=1e-4)
    @test isapprox(sin(e.alpha2 / 2), sin(0.5); rtol=1e-4) && abs(e.omega2) < 1e-12
    # through fit_problem, with the axis given; and an axis out of the image plane gives only the position
    p, u = fit_problem(
        SpCapRing(), both, tiny(both); params=(axis1=ParamToFit((π / 2, 1.1)),)
    )
    θ = full_parameters(u, p.parameter_map)
    @test θ.r1 ≈ 50 && isapprox(θ.z2, 100; rtol=1e-4) && θ.z1 == 0
    e = estimate_start(SpCapRing(), both, tiny(both), direction(π / 2 - 0.01, 1.1))
    @test keys(e) == (:x1, :y1)
    # the geometric median (derivations.qmd, @eq-start-geometric-median) of an isosceles triangle with vertices (±1, 0) and (0, 2), all its angles below 120°, is its Fermat point, on the axis of symmetry where the base subtends 120°: (0, 1/√3). Weiszfeld's iteration converges linearly, so the error is a fixed multiple of the last step (here half of it): to 10⁻¹¹ with steps down to 10⁻¹²
    @test isapprox(
        LocMoFit.geometric_median([-1.0 1.0 0.0; 0.0 0.0 2.0]; tol=1e-12),
        [0, 1 / sqrt(3)];
        atol=1e-11,
    )
    # so the localizations kept, and the start, turn and shift with the site: the cap above the ring with errors of up to 8 nm and 60 background localizations within 300 nm, turned by β = 2.3 about the origin and moved 40 µm off it, along the turned axis; the start's shape is the same and its position turned and moved, up to rounding (the median decides only which localizations are kept)
    sub = both[:, 1:20:end]
    noisy = hcat(
        sub .+ 8 .* [pseudo(d + 30, i) for d in 1:2, i in axes(sub, 2)],
        [300 * pseudo(d + 40, i) for d in 1:2, i in 1:60] .+ c[1:2],
    )
    β, t = 2.3, [4e4, -3e4]
    Q = [cos(β) -sin(β); sin(β) cos(β)]
    moved = Q * noisy .+ t
    e = estimate_start(SpCapRing(), noisy, fill(5.0, size(noisy)), ns)
    em = estimate_start(SpCapRing(), moved, fill(5.0, size(moved)), [Q * ns[1:2]; 0])
    @test length(LocMoFit.site_frame(moved, fill(5.0, size(moved))).c) ==
        length(LocMoFit.site_frame(noisy, fill(5.0, size(noisy))).c) <
        size(noisy, 2)
    @test isapprox([em.x1, em.y1], Q * [e.x1, e.y1] + t; atol=1e-6)
    @test cos(em.phi1 - e.phi1 - β) ≈ 1 && em.theta1 ≈ e.theta1
    for k in (:r1, :z2, :s2, :alpha2, :omega2)
        @test isapprox(em[k], e[k]; rtol=1e-8, atol=1e-10)
    end
    # a model without an estimate of its shape starts from its defaults, but with component 1 at the localizations' weighted center: here c, about which the two rings are symmetric; the background's fraction starts at 0.1 and the three components' at 0.3 each, so ω₀ = log(0.1/0.3)
    p, u = fit_problem(Composite(Ring(), Ring(), Ring()), two, fill(2.0, size(two)))
    θ = full_parameters(u, p.parameter_map)
    @test [θ.x1, θ.y1, θ.z1] ≈ c
    @test θ.omega0 ≈ log(1 / 3)
    @test Base.structdiff(θ, NamedTuple{(:x1, :y1, :z1, :omega0)}) ==
        Base.structdiff(default_parameters(p.model, Float64), NamedTuple{(:x1, :y1, :z1)})
end

include("fit.jl")
