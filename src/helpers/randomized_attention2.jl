"""
    RandomizedAttention2{C} <: AbstractExplicitLayer

An optimized, type-stable randomized scaled dot-product attention layer.
Bypasses standard Dense layer containers to work directly on (Sequence, Features) layouts,
eliminating layout transpositions and runtime dynamic dispatch.
"""
struct RandomizedAttention2{C<:Compressor} <: LuxCore.AbstractLuxLayer
    in_dims::Int
    out_dims::Int
    compressor::C
end

# Implement the parameters (ps) initialization explicitly
function LuxCore.initialparameters(rng::AbstractRNG, layer::RandomizedAttention2)
    # Match the initialization scaling of standard Dense layers (Glow/Xavier uniform)
    scale = sqrt(6.0 / (layer.in_dims + layer.out_dims))
    return (
        Wq = (rand(rng, Float32, layer.out_dims, layer.in_dims) .- 0.5f0) .* (2.0f0 * scale),
        Wk = (rand(rng, Float32, layer.out_dims, layer.in_dims) .- 0.5f0) .* (2.0f0 * scale),
        Wv = (rand(rng, Float32, layer.out_dims, layer.in_dims) .- 0.5f0) .* (2.0f0 * scale)
    )
end

# Implement a strictly type-stable state initialization
function LuxCore.initialstates(rng::AbstractRNG, layer::RandomizedAttention2)
    # Dummy allocation on a 1x1 matrix so the compiler knows the exact type 
    # of the CompressorRecipe from line one, avoiding 'nothing' type-splitting!
    dummy_matrix = zeros(Float32, 1, layer.out_dims)
    initial_recipe = complete_compressor(layer.compressor, dummy_matrix)
    
    return (
        recipe = initial_recipe,
        is_initialized = false
    )
end

# Highly optimized forward pass
function (l::RandomizedAttention2)(X::AbstractMatrix, ps, st)
    # 1. Linear feature projections without changing memory layouts!
    # X is (seq_len, in_dims) and ps.W is (out_dims, in_dims)
    # X * W' yields (seq_len, out_dims) perfectly matches Method 2
    Q = X * ps.Wq'
    K = X * ps.Wk'
    V = X * ps.Wv'

    # 2. Type-stable Compressor Lifecycle Management
    curr_recipe = st.recipe
    if !st.is_initialized
        # Instantiate the full size structure once
        curr_recipe = complete_compressor(l.compressor, K)
        st = (recipe = curr_recipe, is_initialized = true)
    # else
    #     # Update mutable buffers in-place without type changes
    #     update_compressor!(curr_recipe, K)
    end

    # 3. Direct RLA matrix compression
    K_comp = curr_recipe * K
    V_comp = curr_recipe * V

    # 4. Attention Math Block
    d_k = size(K_comp, 2)
    scores = (Q * K_comp') / sqrt(Float32(d_k))
    
    # Stable row-wise softmax
    scores = scores .- maximum(scores, dims=2)
    weights = exp.(scores) ./ sum(exp.(scores), dims=2)
    
    Y = weights * V_comp

    return Y, st
end