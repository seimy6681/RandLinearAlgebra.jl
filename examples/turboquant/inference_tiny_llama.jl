using Pkg
Pkg.activate(".")

using Downloads
using SafeTensors
using JSON3
using Lux
using Random
using LinearAlgebra
using Transformers
using Transformers.HuggingFace

# =====================================================================
# 1. ENVIRONMENT & CACHE SETUP
# =====================================================================
weights_url = "https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0/resolve/main/model.safetensors"
local_file = "tinyllama_model.safetensors"

if !isfile(local_file)
    println("📥 Downloading raw binary matrices via native Julia Utilities...")
    Downloads.download(weights_url, local_file)
    println("🎉 Download complete!")
else
    println("💾 Found local binary weight cache.")
end

println("📦 Loading Tokenizer and Weight Matrices into RAM...")
raw_weights = SafeTensors.load_safetensors(local_file)

# Fetch the native HuggingFace tokenizer for TinyLlama
tokenizer = HuggingFace.load_tokenizer("TinyLlama/TinyLlama-1.1B-Chat-v1.0")

# Model Layout Hyperparameters
const dim_model  = 2048
const n_heads    = 32
const n_kv_heads = 4
const n_layers   = 22
const vocab_size = 32000

# =====================================================================
# 2. DEFINING THE WHITE-BOX LUX ATTENTION LAYER
# =====================================================================
struct TurboQuantAttention <: Lux.AbstractLuxLayer
    dim::Int
    n_heads::Int
    n_kv_heads::Int
end

TurboQuantAttention(dim::Int, n_heads::Int) = TurboQuantAttention(dim, n_heads, 4)

function Lux.initialparameters(rng::AbstractRNG, layer::TurboQuantAttention)
    head_dim = layer.dim ÷ layer.n_heads
    kv_dim   = layer.n_kv_heads * head_dim
    return (
        wq = zeros(Float32, layer.dim, layer.dim),
        wk = zeros(Float32, kv_dim, layer.dim),
        wv = zeros(Float32, kv_dim, layer.dim),
        o_proj = zeros(Float32, layer.dim, layer.dim)
    )
end

function Lux.apply(layer::TurboQuantAttention, x, ps, st)
    # x shape is (dim_model, seq_len)
    # Transposing weights for standard Julia column-major math
    Wq, Wk, Wv = ps.wq, ps.wq, ps.wv
    
    Q = Wq * x
    K = Wk * x
    V = Wv * x
    
    # =================================================================
    # 🚀 YOUR TURBOQUANT INTERCEPT LOOP GOES HERE!
    # You can rotate K and V right here before computing attention scores
    # =================================================================
    
    # Highly simplified scaled dot-product attention calculation
    # (Computes basic similarity scores across the sequence timeline)
    scores = (Q' * K) ./ sqrt(Float32(layer.dim ÷ layer.n_heads))
    attn_weights = softmax(scores, dims=2)
    context = V * attn_weights'
    
    # Final attention output projection back into hidden space
    out = ps.o_proj' * context
    return out, st
end

# =====================================================================
# 3. INITIALIZING LUX AND INJECTING REAL WEIGHTS
# =====================================================================
println("⚙️ Constructing Lux model framework and importing parameters...")

# Build a sequential chain containing all 22 layers
lux_transformer = Lux.Chain(
    Tuple(TurboQuantAttention(dim_model, n_heads) for _ in 1:n_layers)...
)

rng = Random.default_rng()
ps_lux, st_lux = Lux.setup(rng, lux_transformer)

# Build a separate container block for our model's input/output vocabulary heads
lm_components = (
    embed = raw_weights["model.embed_tokens.weight"], # Size: (32000, 2048)
    norm  = raw_weights["model.norm.weight"],         # Final RMSNorm scale array
    head  = raw_weights["lm_head.weight"]             # Output vocabulary predictor
)

# Loop over every layer and bind the raw BFloat16 weights cleanly into Lux
for i in 1:n_layers
    layer_key = Symbol("layer_$i")
    
    # Inject real data into our active parameter tree
    ps_lux[layer_key].wq .= Float32.(raw_weights["model.layers.$(i-1).self_attn.q_proj.weight"])
    ps_lux[layer_key].wk .= Float32.(raw_weights["model.layers.$(i-1).self_attn.k_proj.weight"])
    ps_lux[layer_key].wv .= Float32.(raw_weights["model.layers.$(i-1).self_attn.v_proj.weight"])
    ps_lux[layer_key].o_proj .= Float32.(raw_weights["model.layers.$(i-1).self_attn.o_proj.weight"])
end

# =====================================================================
# 🚀 4. AUTOREGRESSIVE TEXT GENERATION LOOP (PROMPT -> ANSWER)
# =====================================================================
println("\n🤖 SYSTEM READY.")
print("✍️ Enter your prompt: ")
user_prompt = "The capital of France is"
println(user_prompt)

# Convert your string characters into vocabulary index tokens
input_tokens = Transformers.TextEncoders.encode(tokenizer, user_prompt).token

println("\nGenerating response token-by-token...")
print(user_prompt, " ")

# Generate up to 10 tokens sequentially
for step in 1:10
    # Step A: Convert the current text tokens into dense mathematical vectors
    # Slicing columns from the embedding matrix to build our hidden state
    x_input = zeros(Float32, dim_model, length(input_tokens))
    for (t_idx, token_id) in enumerate(input_tokens)
        # Handle lookup bounding safely
        tid = clamp(Int(token_id), 1, vocab_size)
        x_input[:, t_idx] .= Float32.(lm_components.embed[tid, :])
    end
    
    # Step B: Run the hidden vectors through your 22 white-box Lux layers!
    hidden_states, _ = Lux.apply(lux_transformer, x_input, ps_lux, st_lux)
    
    # Get the vector profile corresponding to the very last token generated
    last_token_vector = hidden_states[:, end]
    
    # Step C: Output LM Head logic (Map vectors back into vocabulary options)
    # Normalize the output vector using the model's final weights
    normed_vector = last_token_vector .* Float32.(lm_components.norm)
    logits = Float32.(lm_components.head) * normed_vector
    
    # Choose the absolute most likely next word ID (greedy decoding)
    next_token_id = argmax(logits)
    push!(input_tokens, next_token_id)
    
    # Decode the single integer token ID back into a readable string word
    word_piece = Transformers.TextEncoders.decode(tokenizer, [next_token_id])
    print(word_piece, "")
    flush(stdout)
end
println("\n\n🏁 Text generation loop complete.")