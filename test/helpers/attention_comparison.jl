using Test
using Random
using Lux
using LinearAlgebra
using StableRNGs

if !isdefined(Main, :RandLinearAlgebra)
    include("../../src/RandLinearAlgebra.jl")
    using .RandLinearAlgebra
end

include("../../examples/attention/helpers/attention.jl")
include("../../src/helpers/randomized_attention2.jl") # Load version 2!

@testset "Sequence-Compressed Attention Comparison" begin
    rng = StableRNG(42)
    
    seq_len = 2^11         # N = 2048 tokens
    in_dims = 64           # Input embedding channels
    out_dims = 32          # D = 32 hidden attention channels
    compression_dim = 1024   # m = 64 compressed sequence length
    
    X = randn(rng, Float32, seq_len, in_dims)
    
    # Instantiate optimized version 2 layer
    layer = RandomizedAttention2(in_dims, out_dims, Gaussian(compression_dim=compression_dim))
    ps = LuxCore.initialparameters(rng, layer)
    st = LuxCore.initialstates(rng, layer)
    
    # Extract weights to use in standalone math
    Wq_raw = ps.Wq
    Wk_raw = ps.Wk
    Wv_raw = ps.Wv

    println("\n======================================================================")
    println("   SEQUENCE-COMPRESSED ATTENTION BENCHMARK (N = $seq_len, m = $compression_dim)")
    println("======================================================================")
    
    # --- METHOD 1: PURE CONVENTIONAL ATTENTION (UNCOMPRESSED) ---
    t_pure = @elapsed Y_pure = attention(X, Wq_raw', Wk_raw', Wv_raw')
    println(" [1] Pure Conventional Attention Time : $(round(t_pure * 1000, digits=2)) ms")
    
    # --- METHOD 3: OPTIMIZED LUX LAYER v2 ---
    # Warm-up: initializes recipe and removes compilation overhead from timing
    _, warm_st = layer(X, ps, st)

    # Timed layer run
    local Y_custom, final_st
    t_custom_layer = @elapsed begin
        Y_custom, final_st = layer(X, ps, warm_st)
    end

    println(" [3] Your Lux Attention Layer Time: $(round(t_custom_layer * 1000, digits=2)) ms")

    # --- METHOD 2: STANDALONE SEQUENCE-COMPRESSED REFERENCE ---
    local Y_standalone_comp
    recipe_ref = final_st.recipe # use the same recipe from the Lux layer for a fair comparison

    t_standalone_comp = @elapsed begin
        Q_ref = X * Wq_raw'
        K_ref = X * Wk_raw'
        V_ref = X * Wv_raw'
        
        
        K_ref_comp = recipe_ref * K_ref  
        V_ref_comp = recipe_ref * V_ref  
        
        d_k = size(K_ref_comp, 2)
        scores_ref = (Q_ref * K_ref_comp') / sqrt(Float32(d_k)) 
        scores_ref = scores_ref .- maximum(scores_ref, dims=2)
        weights_ref = exp.(scores_ref) ./ sum(exp.(scores_ref), dims=2)
        Y_standalone_comp = weights_ref * V_ref_comp 
    end

    println(" [2] Standalone Sequence-Compressed Time: $(round(t_standalone_comp * 1000, digits=2)) ms")
    
   
    # --- VERIFY MATHEMATICAL EQUIVALENCE ---
    equivalence_error = norm(Y_standalone_comp - Y_custom) / norm(Y_standalone_comp)
    println(" Equivalence Error (Layer vs Standalone Comp): $(equivalence_error)")
    
    # 1. Metrics for Method 3: Optimized Lux Layer vs Pure Attention
    error_layer_vs_pure = norm(Y_pure - Y_custom) / norm(Y_pure)
    max_diff_layer_vs_pure = maximum(abs.(Y_pure - Y_custom))
    
    # 2. Metrics for Method 2: Standalone Compressed Reference vs Pure Attention
    error_standalone_vs_pure = norm(Y_pure - Y_standalone_comp) / norm(Y_pure)
    max_diff_standalone_vs_pure = maximum(abs.(Y_pure - Y_standalone_comp))
    
    println(" [Layer v2 vs Pure Attention]")
    println("   -> Relative Approximation Error : $(round(error_layer_vs_pure * 100, digits=2))%")
    println("   -> Max Absolute Difference      : $(max_diff_layer_vs_pure)")
    println("----------------------------------------------------------------------")
    println(" [Standalone Comp vs Pure Attention]")
    println("   -> Relative Approximation Error : $(round(error_standalone_vs_pure * 100, digits=2))%")
    println("   -> Max Absolute Difference      : $(max_diff_standalone_vs_pure)")
    println("======================================================================\n")
    cos_sim = dot(vec(Y_pure), vec(Y_custom)) / (norm(Y_pure) * norm(Y_custom))
    println("Cosine similarity: ", cos_sim)

    # --- FINAL TEST ASSERTIONS ---

    @test equivalence_error < 1e-5
    @test size(Y_custom) == (seq_len, out_dims)

    # Numerical Stability Invariance Assertion
    @testset "Numerical Stability Execution" begin
        X_extreme = randn(rng, Float32, seq_len, in_dims) .* 500.0f0
        Y_extreme, _ = layer(X_extreme, ps, final_st)
        @test !any(isnan, Y_extreme)
        @test !any(isinf, Y_extreme)
    end
end