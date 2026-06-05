"""
    _apply_compression(recipe::CompressorRecipe, A::AbstractMatrix)

An internal helper function that evaluates the `cardinality` of a `CompressorRecipe` 
and applies the compression operator (`op`) to the matrix `A` from the correct side.

### Behavior
- If `cardinality` is `Left()`, it performs left-multiplication: `recipe.op * A` (reduces rows).
- If `cardinality` is `Right()`, it performs right-multiplication: `A * recipe.op` (reduces columns).

Returns the compressed out-of-place matrix product.
"""
function _apply_compression(recipe::CompressorRecipe, A::AbstractMatrix)
    if recipe.cardinality isa Left
        return recipe.op * A
    elseif recipe.cardinality isa Right
        return A * recipe.op
    else
        throw(ArgumentError("Invalid compressor cardinality: $(recipe.cardinality)"))
    end
end

"""
    RandomizedAttention(in_dims::Int, out_dims::Int, compressor::Compressor)

A Lux neural network layer that computes randomized scaled dot-product attention 
by applying a `Compressor` strategy from `RandLinearAlgebra` to the Key matrix.
"""
@compact class RandomizedAttentionLayer <: Lux.AbstractLuxLayer begin
    @fields begin
        in_dims::Int
        out_dims::Int
        compressor::Compressor
    end

    Wq = Dense(in_dims, out_dims, use_bias=false)
    Wk = Dense(in_dims, out_dims, use_bias=false)
    Wv = Dense(in_dims, out_dims, use_bias=false)

    function Lux.setup(rng:AbstractRNG, layer::RandomizedAttentionLayer)
        ps, st = Lux.setup_default(rng, layer)
        st = merge(st, (recipe = nothing,))
        return ps, st
    end

    # forward pass call operator
    function (l::RandomizedAttentionLayer)(X::AbstractArray, ps, st)
        # project inputs into Query, Key, and Value spaces
        Q, st_q = Wq(X, ps.Wq, st.Wq)
        K, st_k = Wk(X, ps.Wk, st.Wk)
        V, st_v = Wv(X, ps.Wv, st.Wv)

        # manage the RLA compressorRecipe memory
        current_recipe = st.recipe
        if isnothing(current_recipe)
            current_recipe = complete_compressor(l.compressor, K)
        else
            update_compressor!(current_recipe, K)
        end

        # compress the Key matrix using the cardinality wrapper
        K_compressed = _apply_compression(current_recipe, K)

        # compute scaled dot-product attention scores
        d_k = size(K_compressed, 2)
        scores = Q * K_compressed' / sqrt(Float32(d_k))

        # Apply numerically stable row-wise softmax
        scores = scores .- maximum(scores, dims=2)
        weights = exp.(scores) ./ sum(exp.(scores), dims=2)
        Y = weights * V

        # repack modified tracking states into the Lux state dictionary
        new_st = merge(st, (
            Wq, st_q,
            Wk, st_k,
            Wv, st_v,
            recipe = current_recipe,
        ))

        return Y, new_st
    end
end

"""
    RandomizedAttention(in_dims::Int, out_dims::Int, compressor::Compressor) -> RandomizedAttentionLayer

Constructs a randomized scaled dot-product attention layer for the Lux deep learning framework, 
accelerated by a sketching strategy from `RandLinearAlgebra`.

### Arguments
- `in_dims::Int`: The channel/feature dimension of the input data stream (e.g., embedding size).
- `out_dims::Int`: The projected dimension for the Query, Key, and Value spaces.
- `compressor::Compressor`: A configuration struct from `RandLinearAlgebra` (e.g., `Gaussian(...)`) 
  defining the randomized matrix sketching strategy applied to the Keys.

### Returns
A stateless `RandomizedAttentionLayer` blueprint ready to be initialized via `Lux.setup`.

### Example
```julia
using Lux, Random, RandLinearAlgebra

# Create the layer blueprint with a Gaussian compressor
layer = RandomizedAttention(512, 64, Gaussian(compression_dim=32))

# Initialize the trainable weights (ps) and state containers (st)
rng = Xoshiro(42)
ps, st = Lux.setup(rng, layer)
"""
function RandomizedAttention(in_dims::Int, out_dims::Int, compressor::Compressor)
    return RandomizedAttentionLayer(in_dims, out_dims, compressor)
end


