using KoLesky
using Test

@testset "KoLesky.jl" begin
    @testset "MaximinNN.jl" begin
        include("test_MaximinNN.jl")
    end

    @testset "Core behavior" begin
        include("test_core_behavior.jl")
    end

    @testset "Delta measurements" begin
        include("test_Delta_meas.jl")
    end

end


