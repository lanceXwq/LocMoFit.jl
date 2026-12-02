# Fits of the tutorial data (examples/data: one simulated site per model, 15% background, a 300 nm field of view), from the benchmark's moved start: positions +5 nm, sizes ×1.15 (a cap's κ′ ×0.85), starting axes moved by 0.15 rad in θ and ϕ, blur 2 nm, the default signal fraction and shares. Every error must stay within 4× the scatter of one fit, measured over the 20 sites of the accuracy benchmark in the same setting (benchmarks/accuracy/fractions_prior_2026-11-17.txt, background, moved start, Float64; for the cap and the cap with a ring, cap_priors_2026-12-02.txt, since their default priors changed); an axis's error within its mean plus 4× its scatter. Under the default prior on the fractions, Dirichlet(2, 5, …, 5), the signal fraction showed no bias there, so it gets 4× its scatter too. The default share prior moves the ring's share of the cap with a ring by +0.0075 there (from 0.3 toward 1/2, derivations/derivations.qmd, @eq-share-map), so that share must stay within 4× its scatter of that bias.

# The helpers are those of tutorial.jl, which runtests.jl includes.

@testset "fit of the ring" begin
    locs, precs, truth, signal = tutorial("ring", 3)
    r = run_locmofit(
        "Ring", locs, precs; params=start_params(moved(truth)), fov_volume=300.0^3
    )
    c, t = only(r.components), only(true_components("Ring", truth, locs, precs))
    @test string(r.result.retcode) == "Success"
    @test all(abs.(c.position - t.position) .< 4 .* [1.254, 1.055, 1.351])
    @test abs(c.r - t.r) < 4 * 0.5464
    @test axis_deg(c.axis, t.axis) < 3.053 + 4 * 1.833
    @test abs(r.signal_fraction - mean(signal)) < 4 * 0.01412
end

@testset "fit of the ring in 2D" begin
    # z is undetermined in 2D and fixed; the axis is known only up to its mirror image through the xy plane
    locs, precs, truth, signal = tutorial("ring2D", 2)
    r = run_locmofit(
        "Ring",
        locs,
        precs;
        params=start_params(merge(moved(truth), (z=truth.z,)); fixed=(:z,)),
        fov_volume=300.0^2,
    )
    c, t = only(r.components), only(true_components("Ring", truth, locs, precs))
    @test string(r.result.retcode) == "Success"
    @test all(abs.(c.position[1:2] - t.position[1:2]) .< 4 .* [1.321, 1.135])
    @test abs(c.r - t.r) < 4 * 0.7496
    @test min(axis_deg(c.axis, t.axis), axis_deg(c.axis, mirror(t.axis))) <
        8.677 + 4 * 4.957
    @test abs(r.signal_fraction - mean(signal)) < 4 * 0.01643
end

@testset "fit of the double ring" begin
    locs, precs, truth, signal, component = tutorial("double_ring", 3)
    r = run_locmofit(
        "DoubleRing", locs, precs; params=start_params(moved(truth)), fov_volume=300.0^3
    )
    c, t = r.components, true_components("DoubleRing", truth, locs, precs)
    @test string(r.result.retcode) == "Success"
    @test all(abs.(c[1].position - t[1].position) .< 4 .* [0.9888, 1.065, 2.58])
    @test all(abs.(c[2].position - t[2].position) .< 4 .* [1.221, 1.389, 2.471])
    @test abs(c[1].r - t[1].r) < 4 * 1.001 && abs(c[2].r - t[2].r) < 4 * 0.6953
    @test axis_deg(c[1].axis, t[1].axis) < 3.842 + 4 * 2.583
    @test axis_deg(c[2].axis, t[2].axis) < 4.688 + 4 * 2.661
    @test abs(r.signal_fraction - mean(signal)) < 4 * 0.01138
    @test abs(r.weights[1] - mean(component[signal] .== 1)) < 4 * 0.03133
end

@testset "fit of the spherical cap" begin
    locs, precs, truth, signal = tutorial("spcap", 3)
    r = run_locmofit(
        "SphericalCap", locs, precs; params=start_params(moved(truth)), fov_volume=300.0^3
    )
    c, t = only(r.components), only(true_components("SphericalCap", truth, locs, precs))
    @test string(r.result.retcode) == "Success"
    @test all(abs.(c.position - t.position) .< 4 .* [3.009, 3.364, 1.739])
    @test abs(c.curvature - t.curvature) < 4 * 1.995e-4
    @test abs(c.alpha - t.alpha) < 4 * 0.03406
    @test angle_deg(c.axis, t.axis) < 2.178 + 4 * 1.427
    @test abs(r.signal_fraction - mean(signal)) < 4 * 0.01509
end

@testset "fit of the cap with a ring" begin
    locs, precs, truth, signal, component = tutorial("spcap_ring", 3)
    r = run_locmofit(
        "SpCapRing", locs, precs; params=start_params(moved(truth)), fov_volume=300.0^3
    )
    c, t = r.components, true_components("SpCapRing", truth, locs, precs)
    center(k) = k.position - k.radius * k.axis                           # the cap's sphere's center
    @test string(r.result.retcode) == "Success"
    @test all(abs.(c[1].position - t[1].position) .< 4 .* [1.277, 1.516, 2.291])
    @test abs(c[1].r - t[1].r) < 4 * 0.8032
    @test axis_deg(c[1].axis, t[1].axis) < 3.563 + 4 * 1.734
    @test all(abs.(center(c[2]) - center(t[2])) .< 4 .* [1.962, 2.153, 9.123])
    @test abs(c[2].radius - t[2].radius) < 4 * 7.121 &&
        abs(c[2].alpha - t[2].alpha) < 4 * 0.1774
    @test angle_deg(c[2].axis, t[2].axis) < 4.091 + 4 * 2.238
    @test abs(r.signal_fraction - mean(signal)) < 4 * 0.01044
    @test abs(r.weights[1] - mean(component[signal] .== 1) - 0.0075) < 4 * 0.01216
end

@testset "fits from the estimated start" begin
    # with no starting values given, every 3D tutorial fit starts from the data and reaches the optimum the moved-start fit reaches (or a better one), the fit that the testsets above check against the truth: its loss no more than 0.01 per localization above, the threshold DESIGN.md counts a miss by, while the wrong maxima found on simulated sites lay 0.04–0.7 above
    for (case, model) in (
        ("ring", "Ring"),
        ("spcap", "SphericalCap"),
        ("double_ring", "DoubleRing"),
        ("spcap_ring", "SpCapRing"),
    )
        locs, precs, truth, _ = tutorial(case, 3)
        a = run_locmofit(model, locs, precs; fov_volume=300.0^3)
        m = run_locmofit(
            model, locs, precs; params=start_params(moved(truth)), fov_volume=300.0^3
        )
        @test string(a.result.retcode) == "Success"
        @test a.loss < m.loss + 0.01
    end
end
