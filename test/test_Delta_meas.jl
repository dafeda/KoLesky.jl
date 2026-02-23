using Test
import StaticArrays.SVector
using LinearAlgebra

@testset "Delta measurements" begin
    N = 10
    d = 2
    xs = collect(range(0.05, 0.95; length=N))
    ys = collect(range(0.95, 0.05; length=N))
    x = hcat([SVector{d, Float64}(xs[i], ys[i]) for i = 1:N]...)

    Δδ_coefs = -1.0
    δ_coefs = 1.0
    meas_δ = [KoLesky.PointMeasurement{d}(x[:, i]) for i = 1:N]
    meas_Δδ = [KoLesky.ΔδPointMeasurement{Float64, d}(x[:, i], Δδ_coefs, δ_coefs) for i = 1:N]

    measurements = Vector{Vector{<:KoLesky.AbstractPointMeasurement}}(undef, 2)
    measurements[1] = meas_Δδ
    measurements[2] = meas_δ

    xm = [reduce(hcat, collect.(KoLesky.get_coordinate.(measurements[k]))) for k = 1:length(measurements)]
    ρ = 3.0
    P, ℓ, supernodes = KoLesky.ordering_and_sparsity_pattern(xm, ρ)

    @test length(P) == 2N
    @test sort(P) == collect(1:2N)
    @test all(ℓ[2:end] .<= ℓ[1:end-1])
    @test !isempty(supernodes)

    cov = KoLesky.MaternCovariance7_2(0.2)
    k_neighbors = 3
    ρ_factor = 12.0

    implicit_factor = KoLesky.ImplicitKLFactorization(cov, measurements, ρ_factor, k_neighbors)
    explicit_factor = KoLesky.ExplicitKLFactorization(implicit_factor)

    U = explicit_factor.U
    P_factor = explicit_factor.P
    U_inv = inv(Matrix(U))
    theta_factor = U_inv' * U_inv

    theta = zeros(2N, 2N)
    cov(view(theta, 1:N, 1:N), meas_Δδ)
    cov(view(theta, 1:N, N+1:2N), meas_Δδ, meas_δ)
    view(theta, N+1:2N, 1:N)[:, :] = theta[1:N, N+1:2N]'
    cov(view(theta, N+1:2N, N+1:2N), meas_δ)

    @test norm(theta[P_factor, P_factor] - theta_factor) / norm(theta[P_factor, P_factor]) < 6e-2
end
