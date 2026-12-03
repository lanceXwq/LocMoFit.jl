"""
    Structure(name, model; priors, stages, point_params=(;))

A biological structure: a geometric `model` with what is known about it and how to fit it, so that a user names the structure and gets the recommended fit, while the geometric models stay generic. `priors(axis)` returns the `params` (a `NamedTuple` of [`ParamToFit`](@ref)) that hold in every stage, given the structure's axis `(theta, phi)`; `stages` is a tuple of `NamedTuple`s of `ParamToFit`, what each stage holds, ties or starts at on top of `priors`; `point_params` is passed to every stage. [`run_locmofit`](@ref) fits it in its stages: the first from the estimate along the axis, every later one from the previous fit ([`params_from`](@ref)).
"""
struct Structure{M<:Model,P,S<:Tuple,Q<:NamedTuple}
    name::String
    model::M
    priors::P
    stages::S
    point_params::Q
end
function Structure(name, model; priors, stages, point_params=NamedTuple())
    return Structure(name, model, priors, stages, point_params)
end

"""
    YeastEndocyticSite()

A yeast endocytic site seen from the side in 2D: a `SpCapRing`, the ring at the coat's base and the cap at the invagination's tip on one axis, which [`run_locmofit`](@ref) takes as `axis`, pointing from the ring toward the cap, into the cell (in SMAPpy, perpendicular to the line a biologist draws along the membrane, across the ring: the ROI's angle). Its priors, in every stage: the axis held in the image plane (a Watson girdle with κ = −1000, a tilt of about 1.3°) and turned at most about 25° from the given one (a Watson density about it, with κ = 1/(2·(25°)²)), together one Bingham density; the cap coaxial with the ring (`x2`, `y2` and `axis2` held at 0); the cap's size `s2` under `LogNormal(log(40/√2) + 0.2², 0.2)`, most probably a 40 nm half-sphere's; and SpCapRing's own default priors on `z2` and κ′. Its stages: (1) the cap held as a 40 nm half-sphere (`s2` = 40/√2 nm, κ′ = 1/√2) and the two blurs tied, from the estimate along the given axis; (2) everything free. The points are generated for a ring of 50 nm and the half-sphere in both, so that sites share one point count. A single fit from the same start ends in a worse optimum on some crowded sites (DESIGN.md, A blur per component; Structures named for biology).
"""
function YeastEndocyticSite()
    s, κ = 40 / sqrt(2), 1 / sqrt(2)
    priors(axis) = (
        axis1=ParamToFit(
            Bingham(Watson(0.0, 0.0, -1e3), Watson(axis..., 1 / (2 * deg2rad(25)^2)))
        ),
        x2=ParamToFit(0.0, Fixed()),
        y2=ParamToFit(0.0, Fixed()),
        axis2=ParamToFit((0.0, 0.0), Fixed()),
        s2=ParamToFit(LogNormal(log(s) + 0.2^2, 0.2)),
    )
    stages = (
        (
            s2=ParamToFit(s, Fixed()),
            kappa2=ParamToFit(κ, Fixed()),
            sigma2=ParamToFit(Tied(:sigma1)),
        ),
        NamedTuple(),
    )
    return Structure(
        "yeast endocytic site", SpCapRing(); priors, stages, point_params=(r1=50.0, s2=s)
    )
end

"""
    run_locmofit(structure::Structure, locs, loc_precisions; axis, kwargs...)

Fit `structure` in its stages to one site's 2D localizations seen from the side along `axis`, `(theta, phi)` with `theta` = π/2 (in the image plane), pointing from the structure's first component to its second: the first stage from the estimate along the axis, every later one from the previous fit. `kwargs` (`max_iter`, `tol`, `spacing`, `dtype`, `background`, `fov_volume`, `history`) go to every stage; `params` and `point_params` are the structure's. Returns the last stage's result, as `run_locmofit` of a model returns it, with `stages`, every stage's result in order.
"""
function run_locmofit(
    s::Structure,
    locs::AbstractMatrix{<:Real},
    loc_precisions::AbstractMatrix{<:Real};
    axis,
    kwargs...,
)
    size(locs, 1) == 2 ||
        throw(ArgumentError("a $(s.name) is fitted in 2D, got D = $(size(locs, 1))"))
    abs(cos(axis[1])) < START_IN_PLANE || throw(
        ArgumentError(
            "a $(s.name) needs an axis in the image plane (theta = π/2), got theta = $(axis[1])",
        ),
    )
    for k in (:params, :point_params)
        haskey(kwargs, k) && throw(ArgumentError("a $(s.name) sets its own $k"))
    end
    given = s.priors(axis)
    function fit(params)
        return run_locmofit(
            s.model, locs, loc_precisions; params, point_params=s.point_params, kwargs...
        )
    end
    first = fit(merge(given, (axis1=ParamToFit(axis, given.axis1.prior),), s.stages[1]))
    fits = foldl(Base.tail(s.stages); init=(first,)) do done, stage
        return (done..., fit(params_from(last(done), merge(given, stage))))
    end
    return merge(last(fits), (stages=fits,))
end
