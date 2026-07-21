ENV["VECLIB_MAXIMUM_THREADS"] = string(Sys.CPU_THREADS)

import Pkg; Pkg.activate("."); Pkg.instantiate()
using Downloads, SafeTensors, JSON3, Lux, Random, Serialization, LinearAlgebra, AppleAccelerate, JLD2, Printf
# BLAS.set_num_threads(1)
BLAS.set_num_threads(Sys.CPU_THREADS)

println("--------------------------------------------------")
println("LLaMA 3.2 3B Engine (Lux.jl)")
println("BLAS Threads: ", BLAS.get_num_threads())
println("--------------------------------------------------")


# 1. core modules
include("model.jl")
include("generation.jl")
include("tokenizer.jl")

# Cache configuration
# cache_file = "llama3_mapped_ps.jls"
cache_file = "llama3_ps.jld2"


config_file = "config.json"
hf_token = get(ENV, "HF_TOKEN", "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")
# hf_token = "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"
auth_headers = ["Authorization" => "Bearer $hf_token"]
repo_id = "meta-llama/Llama-3.2-3B"

# --------------------------------------------------------------------
# 2. Fetch Config 
# --------------------------------------------------------------------
config_url = "https://huggingface.co/meta-llama/Llama-3.2-3B/raw/main/config.json"
if !isfile(config_file)
    println("[Setup] Fetching config.json...")
    Downloads.download(config_url, config_file; headers=auth_headers)
end
config = JSON3.read(read(config_file, String))
num_layers = config.num_hidden_layers

# --------------------------------------------------------------------
# 3. Load or Build the Parameter Tree (With Cache Check)
# --------------------------------------------------------------------
t_load_start = time()
mapped_ps = if isfile(cache_file)
    println("[Load]Reading cached weights from $cache_file ===")
    # open(cache_file, "r") do io
    #     deserialize(io)
    # end
    ps_data = jldopen(cache_file, "r") do file
        file["mapped_ps"]
    end
    @printf("Done (%.2f s)\n", time() - t_load_start)
    ps_data
else
    println("[Load] Cache not found. Fetching and Mapping HuggingFace parameters ===")
    println("=== 1. Fetching Llama 3.2 3B Parameters ===")
    
    shards = [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors"
    ]

    raw_weights = Dict{String, Any}()

    for shard in shards
        url = "https://huggingface.co/$repo_id/resolve/main/$shard"
        local_file = shard
        if !isfile(local_file)
            println("   ├── Downloading $shard (~3GB)...")
            Downloads.download(url, local_file; headers=auth_headers)
            println("Download complete: $local_file")
        end
        print("   ├── Parsing $shard into memory...")
        t_shard = time()
        merge!(raw_weights, SafeTensors.load_safetensors(local_file))
        @printf("Done (%.2f s)\n", time() - t_shard)
    end

    println("   └── 2. Structurally mapping weight matrices===")
    t_map = time()
    ps = (
        tok_embeddings = (weight = permutedims(raw_weights["model.embed_tokens.weight"]),),
        
        layers = NamedTuple{Tuple(Symbol("layer_$i") for i in 0:(num_layers-1))}(
            map(0:(num_layers - 1)) do i
                (
                    rms_norm = (weight = raw_weights["model.layers.$i.input_layernorm.weight"],),

                    # block.attention
                    attention = (
                        w_q = raw_weights["model.layers.$i.self_attn.q_proj.weight"],
                        w_k = raw_weights["model.layers.$i.self_attn.k_proj.weight"],
                        w_v = raw_weights["model.layers.$i.self_attn.v_proj.weight"],
                        w_o = raw_weights["model.layers.$i.self_attn.o_proj.weight"],
                        
                        # w_q = (weight = raw_weights["model.layers.$i.self_attn.q_proj.weight"]),
                        # w_k = (weight = raw_weights["model.layers.$i.self_attn.k_proj.weight"]),
                        # w_v = (weight = raw_weights["model.layers.$i.self_attn.v_proj.weight"]),
                        # w_o = (weight = raw_weights["model.layers.$i.self_attn.o_proj.weight"]),
                    ),
                    # block.ffn_norm
                    ffn_norm = (weight = raw_weights["model.layers.$i.post_attention_layernorm.weight"],),
                    
                    # block.feed_forward
                    feed_forward = (
                        w_gate = raw_weights["model.layers.$i.mlp.gate_proj.weight"],
                        w_up   = raw_weights["model.layers.$i.mlp.up_proj.weight"],
                        w_down = raw_weights["model.layers.$i.mlp.down_proj.weight"],
                    ),
                    # norm = (
                    #     attn_norm = (weight = raw_weights["model.layers.$i.input_layernorm.weight"],),
                    #     ffn_norm  = (weight = raw_weights["model.layers.$i.post_attention_layernorm.weight"],)
                    # )
                )
            end
        ),
        
        norm = (weight = raw_weights["model.norm.weight"],),
        
        # Tied embeddings: explicitly point to the transpose of the input embeddings
        lm_head = (weight = raw_weights["model.embed_tokens.weight"],),
    )
    

    # Empty raw_weights from RAM as early as possible before serializing
    raw_weights = nothing
    GC.gc()
    @printf("Done (%.2f s)\n", time() - t_map)

    println("   └── Caching mapped weights to $cache_file... ")
    # open(cache_file, "w") do io
    #     serialize(io, ps)
    # end
    jldopen(cache_file, "w") do file
        file["mapped_ps"] = ps
    end
    println("Caching complete!")
    ps

end

# convert parameters in 'ps' to Float32
mapped_ps = Lux.f32(mapped_ps)

# --------------------------------------------------------------------
# 4. Initialize the Engine
# --------------------------------------------------------------------
println("[Init] Instantiating Transformer model...")
model_args = ModelArgs(
    dim = config.hidden_size,
    n_layers = config.num_hidden_layers,
    n_heads = config.num_attention_heads,
    n_kv_heads = config.num_key_value_heads,
    vocab_size = config.vocab_size,
    multiple_of = 256, 
    max_seq_len = 2048,
    max_batch_size = 1 # customize
)

transformer = Transformer(model_args)

rng = Random.default_rng()
st = Lux.initialstates(rng, transformer) ###
println("Done.")



# println("=== Warming up (JIT compile) ===")

# function warmup!(transformer, mapped_ps, st, rng)
#     println("=== Warming up (JIT compile) ===")

#     # 1. Warm up the PREFILL path
#     dummy_prompt = reshape([1, 2], 2, 1)
#     logits, warm_st = transformer((dummy_prompt, 1), mapped_ps, st)

#     # 2. Warm up the DECODE path across a few positions
#     for pos in 3:5
#         dummy_token = reshape([1], 1, 1)
#         logits, warm_st = transformer((dummy_token, pos), mapped_ps, warm_st)
#     end

#     println("=== Warm-up complete ===")
# end

# call it:
# warmup!(transformer, mapped_ps, st, rng)
# st = Lux.initialstates(rng, transformer)  # reset polluted KV cache after warm-up

# println("=== Warm-up complete ===")


# --------------------------------------------------------------------
# 5. Generation
# --------------------------------------------------------------------
println("[Init] Loading Meta BPE Tokenizer... ")
tokenizer = load_meta_tokenizer("tokenizer.model")
stop_tokens = Set([128001, 128009]) 
pad_id = 128004
pipeline = LlamaPipeline(transformer, tokenizer, Random.default_rng(), stop_tokens, pad_id)
println("Done.\n")

raw_prompts = [
    "Swimming is ",
    """
    Q: What is the capital of Germany?
    A: Berlin

    Q: What is the capital of France?
    A:""",  
]

prompt_tokens = map(raw_prompts) do text
    ids32 = encode(pipeline.tokenizer, text; add_bos=true, add_eos=false)
    return Int.(ids32)
end

println("==================================================")
println("STARTING INFERENCE DEMONSTRATION")
println("==================================================")

for (i, prompt_text) in enumerate(raw_prompts)
    println("\n--- Prompt $i ---")

    ids32 = encode(pipeline.tokenizer, prompt_text; add_bos=true, add_eos=false)
    tokens = [Int.(ids32)]

    st_fresh = Lux.initialstates(pipeline.rng, pipeline.model)

    t_gen_start = time()
    out_tokens, _ = generate(
        pipeline,
        mapped_ps,
        st_fresh,
        tokens;
        max_gen_len=10,
        temperature=0.0, # understand!!
        top_p=0.9, 
        echo=false
    )
    t_gen_total = time() - t_gen_start
    
    response_text = decode(pipeline.tokenizer, Int32.(out_tokens[1]))
    num_gen_tokens = length(out_tokens[1])

    println("Output: \"$response_text\"")
    @printf("Performance: %d tokens generated in %.2f s (%.2f tokens/sec)\n", 
            num_gen_tokens, t_gen_total, num_gen_tokens / t_gen_total)

    # for i in eachindex(raw_prompts, out_tokens)    
    #     response_text = decode(pipeline.tokenizer, Int32.(out_tokens[i]); skip_special=true)
        
    #     println("Prompt:  \"$(raw_prompts[i])\"")
    #     println("Model:   \"$response_text\"")
    #     println("---")
end

println("\n==================================================")
println("DEMO COMPLETE")
println("==================================================")