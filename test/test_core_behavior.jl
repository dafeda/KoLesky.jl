using Test
using LinearAlgebra

@testset "Measurements" begin
    x = [0.0 0.5 1.0;
         0.25 0.75 0.5]

    meas = KoLesky.point_measurements(x)
    @test length(meas) == 3
    @test KoLesky.get_coordinate(meas[2]) == [0.5, 0.75]

    meas_dims2 = KoLesky.point_measurements(Matrix(x'), dims=2)
    @test length(meas_dims2) == 3
    @test KoLesky.get_coordinate(meas_dims2[2]) == KoLesky.get_coordinate(meas[2])
    @test KoLesky.get_coordinate(meas_dims2[3]) == [1.0, 0.5]

    @test_throws ErrorException KoLesky.point_measurements(x; dims=3)
end

@testset "Ordering invariants" begin
    x = [0.00 0.05 0.10 0.15 0.20 0.25 0.30 0.35 0.40 0.45 0.50 0.55 0.60 0.65 0.70 0.75 0.80 0.85 0.90 0.95;
         0.95 0.90 0.85 0.80 0.75 0.70 0.65 0.60 0.55 0.50 0.45 0.40 0.35 0.30 0.25 0.20 0.15 0.10 0.05 0.00]

    P, ℓ = KoLesky.maximin_ordering(x)
    @test sort(P) == collect(1:size(x, 2))
    # Maximin insertion radii should be non-increasing.
    @test all(ℓ[2:end] .<= ℓ[1:end-1])

    x1 = [0.0 0.2 0.4 0.6 0.8 0.1 0.3;
          0.1 0.3 0.5 0.7 0.9 0.2 0.4]
    x2 = [0.05 0.15 0.25 0.35 0.45 0.55 0.65 0.75 0.85;
          0.85 0.75 0.65 0.55 0.45 0.35 0.25 0.15 0.05]
    P_blocked, _ = KoLesky.maximin_ordering([x1, x2])
    # First block positions must map to first block indices.
    @test all(P_blocked[1:length(x1[1, :])] .<= size(x1, 2))
    # Remaining positions must map to second block indices.
    @test all(P_blocked[(size(x1, 2) + 1):end] .> size(x1, 2))
end

@testset "Covariance and factorization" begin
    x = [0.01 0.08 0.15 0.22 0.29 0.36 0.43 0.50 0.57 0.64 0.71 0.78 0.85 0.92;
         0.92 0.85 0.78 0.71 0.64 0.57 0.50 0.43 0.36 0.29 0.22 0.15 0.08 0.01]
    measurements = KoLesky.point_measurements(x)
    cov = KoLesky.MaternCovariance5_2(0.2)

    K = zeros(length(measurements), length(measurements))
    cov(K, measurements)

    @test issymmetric(K)
    @test all(isapprox.(diag(K), 1.0; atol=1e-12, rtol=0.0))

    explicit = KoLesky.ExplicitKLFactorization(cov, measurements, 1e6)
    K_approx = KoLesky.assemble_covariance(explicit)
    @test isapprox(K_approx, K; rtol=1e-8, atol=1e-10)

    implicit = KoLesky.ImplicitKLFactorization(cov, measurements, 1e6)
    explicit_from_implicit = KoLesky.ExplicitKLFactorization(implicit)
    K_approx_2 = KoLesky.assemble_covariance(explicit_from_implicit)
    @test isapprox(K_approx_2, K; rtol=1e-8, atol=1e-10)
end
