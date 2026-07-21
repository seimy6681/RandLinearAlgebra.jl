using Lux, Random, LinearAlgebra, NNlib, Statistics, AppleAccelerate, Printf

struct ModelArgs
    dim::Int
    n_layers::Int
    n_heads::Int
    n_kv_heads::Int
    vocab_size::Int
    multiple_of::Int
    norm_eps::Float64
    max_batch_size::Int
    max_seq_len::Int
    head_dim::Int
    n_rep::Int
    intermediate_size::Int
    
    # RoPE extra configurations
    rope_theta::Float32
    rope_factor::Float32
    high_freq_factor::Float32
    low_freq_factor::Float32
    original_max_position_embeddings::Float32
    
    function ModelArgs(; dim=3072, n_layers=28, n_heads=32, n_kv_heads=8, 
                         vocab_size=128256, multiple_of=256, norm_eps=1e-5, 
                         max_batch_size=8, max_seq_len=2048,
                         intermediate_size=8192, 
                         rope_theta=500000.0f0, rope_factor=32.0f0,
                         high_freq_factor=4.0f0, low_freq_factor=1.0f0,
                         original_max_position_embeddings=8192.0f0)
        
        head_dim = dim ÷ n_heads
        n_rep = n_heads ÷ n_kv_heads
        
        new(dim, n_layers, n_heads, n_kv_heads, vocab_size, multiple_of, 
            norm_eps, max_batch_size, max_seq_len, head_dim, n_rep,
            intermediate_size, 
            rope_theta, rope_factor, high_freq_factor, low_freq_factor, 
            original_max_position_embeddings)
    end
end

# --------------------------------------------------------------------
# 1. Root Mean Square Layer Normalization (RMSNorm)
# --------------------------------------------------------------------
function rms_norm(x::AbstractArray{T}, weight::AbstractArray, eps=1e-6) where T
    # Cast eps to T (Float32) to prevent the silent type promotion!
    rms = sqrt.(mean(x.^2, dims=1) .+ T(eps))
    return (x ./ rms) .* weight
end

struct RMSNormLayer <: Lux.AbstractLuxLayer
    dim::Int
    eps::Float64
    RMSNormLayer(dim::Int, eps::Float64=1e-6) = new(dim, eps)
end

function Lux.initialparameters(rng::AbstractRNG, layer::RMSNormLayer)
    return (weight = ones(Float32, layer.dim),) 
end

Lux.initialstates(rng::AbstractRNG, layer::RMSNormLayer) = NamedTuple()

function (layer::RMSNormLayer)(x::AbstractArray, ps::NamedTuple, st::NamedTuple)
    y = rms_norm(x, ps.weight, layer.eps)
    return y, st
end

# --------------------------------------------------------------------
# 2. Swish Gated Linear Unit Feed-Forward Network Layer (SwiGLU FFN)
# --------------------------------------------------------------------
function swiglu(x::AbstractArray{T}, w_gate::AbstractArray, w_up::AbstractArray, w_down::AbstractArray) where T
    hidden_dim, seq_len, batch_size = size(x)
    # 1. Flatten x from 3D to 2D: (hidden_dim, seq_len * batch_size)
    x_flat = reshape(x, hidden_dim, seq_len * batch_size)

    # 2. Standard Matrix * Matrix multiplication
    gate_flat = w_gate * x_flat
    up_flat = w_up * x_flat

    # 3. Swish element-wise gating calculation (Notice the '1.0f0's to keep it Float32!)
    hidden_flat = @. gate_flat * (1.0f0 / (1.0f0 + exp(-gate_flat))) * up_flat
    # 4. Project back down from intermediate_dim to hidden_dim
    output_flat = w_down * hidden_flat
    # 5. Reshape back to 3D before returning to the residual stream
    return reshape(output_flat, hidden_dim, seq_len, batch_size)
end

struct SwiGLUFFNLayer <: Lux.AbstractLuxLayer
    hidden_dim::Int
    intermediate_dim::Int
end

function Lux.initialparameters(rng::AbstractRNG, layer::SwiGLUFFNLayer)
    return (
    w_gate = Lux.glorot_uniform(rng, Float32, layer.intermediate_dim, layer.hidden_dim),
    w_up = Lux.glorot_uniform(rng, Float32, layer.intermediate_dim, layer.hidden_dim),
    w_down = Lux.glorot_uniform(rng, Float32, layer.hidden_dim, layer.intermediate_dim)
    )
end

Lux.initialstates(rng::AbstractRNG, layer::SwiGLUFFNLayer) = NamedTuple()

function (layer::SwiGLUFFNLayer)(x::AbstractArray, ps::NamedTuple, st::NamedTuple)
    y = swiglu(x, ps.w_gate, ps.w_up, ps.w_down)
    return y, st
end

# ====================================================================
# 3. Llama 3.2 Non-Uniform RoPE (Rotary Position Embeddings)
# ====================================================================
function compute_llama3_parameters(config::Dict, dim::Int)
    base = Float32(config["rope_theta"])
    factor = Float32(config["factor"])
    high_freq_factor = Float32(config["high_freq_factor"])
    low_freq_factor = Float32(config["low_freq_factor"])
    old_context_len = Float32(config["original_max_position_embeddings"])
    
    attention_factor = 1.0f0 

    idx = Float32.(0:2:(dim-1))
    inv_freq = 1.0f0 ./ (base .^ (idx ./ dim))
    wavelen = (2.0f0 * Float32(pi)) ./ inv_freq

    high_freq_wavelen = old_context_len / high_freq_factor
    low_freq_wavelen = old_context_len / low_freq_factor

    inv_freq_scaled = map(zip(inv_freq, wavelen)) do (ω, λ)
        if λ < high_freq_wavelen
            return ω
        elseif λ > low_freq_wavelen
            return ω / factor
        else
            smooth = ((old_context_len / λ) - low_freq_factor) / (high_freq_factor - low_freq_factor)
            return (1.0f0 - smooth) * (ω / factor) + smooth * ω
        end
    end

    return inv_freq_scaled, attention_factor
end

function precompute_freqs_cis_llama3(head_dim::Int, max_seq_len::Int, config::Dict)
    freqs, _ = compute_llama3_parameters(config, head_dim)
    t = Float32.(0:(max_seq_len-1))
    angles = t * transpose(freqs) 
    return cos.(angles), sin.(angles)
end

function rope(xq::AbstractArray, xk::AbstractArray, freqs_cos::AbstractArray, freqs_sin::AbstractArray, start_pos::Int)
    head_dim, n_heads, seq_len, batch = size(xq)

    end_pos = start_pos + seq_len - 1
    cos_sliced = freqs_cos[start_pos:end_pos, :]
    sin_sliced = freqs_sin[start_pos:end_pos, :]

    # cos_rep = repeat(transpose(cos_sliced), inner=(2,1))
    # sin_rep = repeat(transpose(sin_sliced), inner=(2,1))

    # NEW — block concat: duplicate frequencies across first-half/second-half
    cos_t = transpose(cos_sliced)   # (head_dim/2, seq_len)
    sin_t = transpose(sin_sliced)
    cos_rep = vcat(cos_t, cos_t)    # (head_dim, seq_len)
    sin_rep = vcat(sin_t, sin_t)

    cos_b = reshape(cos_rep, head_dim, 1, seq_len, 1)
    sin_b = reshape(sin_rep, head_dim, 1, seq_len, 1)

    # function swizzle(x)
    #     x_reshaped = reshape(x, 2, div(head_dim, 2), size(x)[2:end]...)
    #     x1 = x_reshaped[1:1, :, :, :, :]
    #     x2 = x_reshaped[2:2, :, :, :, :]
    #     x_swizzled = vcat(-x2, x1)
    #     return reshape(x_swizzled, size(x))
    # end

    function rotate_half(x::AbstractArray)
        head_dim = size(x, 1)
        half = div(head_dim, 2)
        x1 = x[1:half, :, :, :]
        x2 = x[half+1:end, :, :, :]
        return vcat(-x2, x1)
    end

    xq_out = (xq .* cos_b) .+ (rotate_half(xq) .* sin_b)
    xk_out = (xk .* cos_b) .+ (rotate_half(xk) .* sin_b)

    return xq_out, xk_out
end

# --------------------------------------------------------------------
# 4. Grouped Query Attention Layer
# --------------------------------------------------------------------
function repeat_kv(x::AbstractArray, n_rep::Int)
    n_rep == 1 && return x
    head_dim, n_kv_heads, seq_len, batch = size(x) 
    x_expanded = reshape(x, head_dim, 1, n_kv_heads, seq_len, batch)
    x_repeated = repeat(x_expanded, 1, n_rep, 1, 1, 1) 
    return reshape(x_repeated, head_dim, n_kv_heads * n_rep, seq_len, batch) 
end

struct Attention <: Lux.AbstractLuxLayer
    hidden_dim::Int    
    n_heads::Int       
    n_kv_heads::Int    
    head_dim::Int      
    max_batch_size::Int
    max_seq_len::Int   

    rope_theta::Float32
    rope_factor::Float32
    high_freq_factor::Float32
    low_freq_factor::Float32
    original_max_position_embeddings::Float32
end

function Lux.initialparameters(rng::AbstractRNG, layer::Attention)
    q_dim = layer.n_heads * layer.head_dim 
    kv_dim = layer.n_kv_heads * layer.head_dim

    return (
        w_q = Lux.glorot_uniform(rng, Float32, q_dim, layer.hidden_dim),
        w_k = Lux.glorot_uniform(rng, Float32, kv_dim, layer.hidden_dim),
        w_v = Lux.glorot_uniform(rng, Float32, kv_dim, layer.hidden_dim),
        w_o = Lux.glorot_uniform(rng, Float32, layer.hidden_dim, q_dim)
    )
end

function Lux.initialstates(rng::AbstractRNG, layer::Attention)
    rope_config = Dict(
        "rope_theta" => layer.rope_theta,
        "factor" => layer.rope_factor,
        "high_freq_factor" => layer.high_freq_factor,
        "low_freq_factor" => layer.low_freq_factor,
        "original_max_position_embeddings" => layer.original_max_position_embeddings
    )
    freqs_cos, freqs_sin = precompute_freqs_cis_llama3(layer.head_dim, layer.max_seq_len, rope_config)

    q_dim = layer.n_heads * layer.head_dim
    kv_dim = layer.n_kv_heads * layer.head_dim

    return (
        cache_k = zeros(Float32, layer.head_dim, layer.n_kv_heads, layer.max_seq_len, layer.max_batch_size),
        cache_v = zeros(Float32, layer.head_dim, layer.n_kv_heads, layer.max_seq_len, layer.max_batch_size),
        freqs_cos = freqs_cos,
        freqs_sin = freqs_sin,
        
        qkv_buf = zeros(Float32, q_dim + 2 * kv_dim, 1),
        # q_buf = zeros(Float32, q_dim, 1),
        # k_buf = zeros(Float32, kv_dim, 1),
        # v_buf = zeros(Float32, kv_dim, 1),
        wo_buffer = zeros(Float32, layer.hidden_dim, 1)
        )
end


# Attention Forward Pass
function (layer::Attention)(x::AbstractArray{T}, start_pos::Int, ps::NamedTuple, st::NamedTuple) where T
    hidden_dim, seq_len, batch_size = size(x) 
    n_groups = div(layer.n_heads, layer.n_kv_heads) 
    scale = T(1.0 / sqrt(layer.head_dim))
    total_tokens = seq_len * batch_size
    x_flat = reshape(x, hidden_dim, total_tokens)

    t0 = time()
    q = ps.w_q * x_flat 
    k = ps.w_k * x_flat 
    v = ps.w_v * x_flat  
    t_qkv = time() - t0

    q = reshape(q, layer.head_dim, layer.n_heads, seq_len, batch_size) 
    k = reshape(k, layer.head_dim, layer.n_kv_heads, seq_len, batch_size) 
    v = reshape(v, layer.head_dim, layer.n_kv_heads, seq_len, batch_size) 

    q, k = rope(q, k, st.freqs_cos, st.freqs_sin, start_pos)
    
    total_seq_len = start_pos + seq_len - 1 

    st.cache_k[:, :, start_pos:total_seq_len, 1:batch_size] .= k
    st.cache_v[:, :, start_pos:total_seq_len, 1:batch_size] .= v
    
    keys   = eltype(st.cache_k) === T ? (@view st.cache_k[:, :, 1:total_seq_len, 1:batch_size]) : T.(st.cache_k[:, :, 1:total_seq_len, 1:batch_size])
    values = eltype(st.cache_v) === T ? (@view st.cache_v[:, :, 1:total_seq_len, 1:batch_size]) : T.(st.cache_v[:, :, 1:total_seq_len, 1:batch_size])

    k_rep = repeat_kv(keys, n_groups) 
    v_rep = repeat_kv(values, n_groups)

    q_perm = permutedims(q, (1, 3, 2, 4))
    k_perm = permutedims(k_rep, (1, 3, 2, 4))
    v_perm = permutedims(v_rep, (1, 3, 2, 4))

    total_n_heads = layer.n_heads * batch_size
    q_3d = reshape(q_perm, layer.head_dim, seq_len, total_n_heads) 
    k_3d = reshape(k_perm, layer.head_dim, total_seq_len, total_n_heads) 
    v_3d = reshape(v_perm, layer.head_dim, total_seq_len, total_n_heads)

    t0 = time()
    scores = batched_mul(batched_adjoint(q_3d), k_3d) .* scale 
    scores_f32 = Float32.(scores) 

    if seq_len > 1
        mask = fill!(similar(scores_f32, Float32, seq_len, seq_len), -Inf32)
        mask = triu(mask, 1)

        if start_pos - 1 > 0
            zeros_prefix = fill!(similar(scores_f32, Float32, seq_len, start_pos - 1), 0.0f0)
            mask = hcat(zeros_prefix, mask)
        end

        scores_f32 .+= mask
    end
    probs = T.(NNlib.softmax(scores_f32; dims=2))

    t0 = time()
    attn_out_3d = batched_mul(v_3d, batched_adjoint(probs)) 
    t_core = time() - t0

    attn_out_4d = reshape(attn_out_3d, layer.head_dim, seq_len, layer.n_heads, batch_size) 
    attn_out = permutedims(attn_out_4d, (1, 3, 2, 4)) 

    attn_flat = reshape(attn_out, layer.n_heads * layer.head_dim, seq_len * batch_size)
    t0 = time()

    wo_out = ps.w_o * attn_flat
    t_wo = time() - t0

    attn_timings = (qkv=t_qkv, core=t_core, wo=t_wo, total=t_qkv + t_core + t_wo)
    return reshape(wo_out, hidden_dim, seq_len, batch_size), st,attn_timings
end
    

# --------------------------------------------------------------------
# 5. The Transformer Block
# --------------------------------------------------------------------
# Revert back to the standard AbstractLuxLayer
struct TransformerBlock <: Lux.AbstractLuxLayer
    rms_norm     :: RMSNormLayer
    attention    :: Attention
    ffn_norm     :: RMSNormLayer
    feed_forward :: SwiGLUFFNLayer
end

# Explicitly tell Lux how to route and initialize the parameters
function Lux.initialparameters(rng::AbstractRNG, layer::TransformerBlock)
    return (
        rms_norm     = Lux.initialparameters(rng, layer.rms_norm),
        attention    = Lux.initialparameters(rng, layer.attention),
        ffn_norm     = Lux.initialparameters(rng, layer.ffn_norm),
        feed_forward = Lux.initialparameters(rng, layer.feed_forward)
    )
end

# Explicitly tell Lux how to route and initialize the states
function Lux.initialstates(rng::AbstractRNG, layer::TransformerBlock)
    return (
        rms_norm     = Lux.initialstates(rng, layer.rms_norm),
        attention    = Lux.initialstates(rng, layer.attention),
        ffn_norm     = Lux.initialstates(rng, layer.ffn_norm),
        feed_forward = Lux.initialstates(rng, layer.feed_forward)
    )
end

function TransformerBlock(args::ModelArgs)
    return TransformerBlock(
        RMSNormLayer(args.dim, args.norm_eps),
        Attention(
            args.dim, args.n_heads, args.n_kv_heads,
            args.head_dim, args.max_batch_size, args.max_seq_len,
            Float32(args.rope_theta), Float32(args.rope_factor),
            Float32(args.high_freq_factor), Float32(args.low_freq_factor),
            Float32(args.original_max_position_embeddings)
        ),
        RMSNormLayer(args.dim, args.norm_eps),
        SwiGLUFFNLayer(args.dim, args.intermediate_size)
    )
end

function (block::TransformerBlock)(inputs::Tuple{AbstractArray, Int}, ps::NamedTuple, st::NamedTuple)
    x, start_pos = inputs

    norm_attn_x, st_rms = block.rms_norm(x, ps.rms_norm, st.rms_norm)

    t0 = time()
    attn_out, st_attn, t_attn = block.attention(norm_attn_x, start_pos, ps.attention, st.attention)
    h = x .+ attn_out
    
    norm_ffn_h, st_ffn_norm = block.ffn_norm(h, ps.ffn_norm, st.ffn_norm)
    
    t0 = time()
    ffn_out, st_ffn = block.feed_forward(norm_ffn_h, ps.feed_forward, st.feed_forward)
    t_ffn = time() - t0
    out = h .+ ffn_out

    new_st = (
        rms_norm     = st_rms,
        attention    = st_attn,
        ffn_norm     = st_ffn_norm,
        feed_forward = st_ffn
    )
    
    return out, new_st, t_attn, t_ffn
end

# --------------------------------------------------------------------
# 6. Transformer Container
# --------------------------------------------------------------------

struct Transformer <: Lux.AbstractLuxContainerLayer{(:tok_embeddings, :layers, :norm, :lm_head)}    
    tok_embeddings :: Lux.Embedding
    layers         :: NamedTuple
    norm           :: RMSNormLayer
    lm_head        :: Lux.Dense
end

function Transformer(args::ModelArgs)
    tok_embeddings = Lux.Embedding(args.vocab_size => args.dim)
    
    layer_kv = [Symbol("layer_$i") => TransformerBlock(args) for i in 0:(args.n_layers - 1)]
    layers   = NamedTuple(layer_kv)
    
    norm = RMSNormLayer(args.dim, args.norm_eps)
    
    lm_head = Lux.Dense(args.dim => args.vocab_size; use_bias=false)

    return Transformer(tok_embeddings, layers, norm, lm_head)
end

# ====================================================================
# Custom Parameter Initialization for Tied Weights
# ====================================================================
function Lux.initialparameters(rng::AbstractRNG, layer::Transformer)
    # 1. Initialize the embedding parameters normally
    embed_ps = Lux.initialparameters(rng, layer.tok_embeddings)
    
    # 2. Initialize the rest of the sub-components
    layers_ps = Lux.initialparameters(rng, layer.layers)
    norm_ps   = Lux.initialparameters(rng, layer.norm)
    
    return (
        tok_embeddings = embed_ps,
        layers         = layers_ps,
        norm           = norm_ps,
        lm_head        = (weight = embed_ps.weight', ),
    )
end

function (model::Transformer)(inputs::Tuple{AbstractMatrix{Int}, Int}, ps::NamedTuple, st::NamedTuple)
    tokens, start_pos = inputs

    t0 =time()
    h, st_tok = model.tok_embeddings(tokens, ps.tok_embeddings, st.tok_embeddings)
    t_embed = (time() - t0) * 1000

    layer_keys = keys(model.layers)
    updated_states = Vector{Any}(undef, length(layer_keys))
    
    t_qkv_total  = 0.0
    t_core_total = 0.0
    t_wo_total   = 0.0
    t_ffn_total = 0.0

    t0 = time()
    for (i, layer_name) in enumerate(layer_keys)
        
        layer_ps = ps.layers[layer_name]
        layer_st = st.layers[layer_name]
        block    = model.layers[layer_name]
        
        h, n_st,t_attn,t_ffn = block((h, start_pos), layer_ps, layer_st)

        t_qkv_total  += t_attn.qkv
        t_core_total += t_attn.core
        t_wo_total   += t_attn.wo
        t_ffn_total += t_ffn

        updated_states[i] = n_st
    end
    t_attn_total_ms = (t_qkv_total + t_core_total + t_wo_total) * 1000
    t_ffn_ms = t_ffn_total * 1000

    st_layers = NamedTuple{layer_keys}(Tuple(updated_states))
    
    h_norm, st_norm = model.norm(h, ps.norm, st.norm)

    t0 = time()
    hidden_dim, seq_len, batch_size = size(h_norm)
    h_flat = reshape(h_norm, hidden_dim, seq_len * batch_size)

    # if seq_len * batch_size == 1
    #     mul!(st.logits_buf, ps.lm_head.weight, h_flat)   # buffered, single-token decode path
    #     logits = reshape(st.logits_buf, :, seq_len, batch_size)
    #     st_lm = st.lm_head
    # else
    #     logits_flat, st_lm = model.lm_head(h_flat, ps.lm_head, st.lm_head)
    #     logits = reshape(logits_flat, :, seq_len, batch_size)
    # end
    # println("lm_head time: ", round(time()-t0, digits=4), " seconds")
    logits_flat, st_lm = model.lm_head(h_flat, ps.lm_head, st.lm_head)
    logits = reshape(logits_flat, :, seq_len, batch_size)
    t_lm = (time()-t0) * 1000

    new_st = (
        tok_embeddings = st_tok,
        layers         = st_layers,
        norm           = st_norm,
        lm_head        = st_lm,
    )
    t_total_ms = t_embed + t_attn_total_ms + t_ffn_ms + t_lm
    @printf("[Step] Total: %.2f ms | Attn (28x): %.2f ms [QKV: %.2f ms | Core Math: %.2f ms | Wo: %.2f ms] | FFN (28x): %.2f ms\n", 
            t_total_ms, t_attn_total_ms, t_qkv_total * 1000, t_core_total * 1000, t_wo_total * 1000, t_ffn_ms)
    return logits, new_st
end