using Lux, Random, LinearAlgebra, NNlib, Statistics
include("tokenizer.jl")

# --------------------------------------------------------------------
# 1. Top-P (Nucleus) Sampling Implementation
# --------------------------------------------------------------------
"""
    sample_top_p(probs, p)

Performs nucleus sampling across a batch of probability distributions.
Assumes `probs` is shaped as (vocab_size, batch_size).
"""
function sample_top_p(probs::AbstractMatrix{T}, p::Real) where T
    vocab_size, bsz = size(probs)
    next_tokens = Vector{Int}(undef, bsz)
    
    for b in 1:bsz
        p_col = probs[:, b]
        
        # Sort probabilities in descending order
        p_idx = sortperm(p_col, rev=true)
        p_sort = p_col[p_idx]
        
        # Calculate cumulative sum to apply nucleus threshold
        p_sum = cumsum(p_sort)
        
        # Mask out values that exceed cumulative probability p
        # (Allowing at least the first element to prevent empty sets)
        for i in 2:vocab_size
            if p_sum[i-1] > p
                p_sort[i:end] .= 0.0
                break
            end
        end
        
        # Renormalize the distribution
        s = sum(p_sort)
        if s > 0
            p_sort ./= s
        else
            p_sort = fill(1.0 / vocab_size, vocab_size) # Fallback uniform distribution
        end
        
        # Sample using random choice cumulative probability matching
        r = rand()
        c_sum = cumsum(p_sort)
        idx_in_sort = findfirst(x -> x >= r, c_sum)
        idx_in_sort = (idx_in_sort === nothing) ? 1 : idx_in_sort
        
        next_tokens[b] = p_idx[idx_in_sort]
    end
    return next_tokens
end

# --------------------------------------------------------------------
# 2. Main Llama Generation Pipeline Struct
# --------------------------------------------------------------------
mutable struct LlamaPipeline{M, T, R<:AbstractRNG}
    model::M
    tokenizer::T       # Replace with your actual Tokenizer struct/instance
    rng::R
    stop_tokens::Set{Int}
    pad_id::Int
end

"""
    generate(pipeline, ps, st, prompt_tokens; max_gen_len, temperature, top_p, echo)

Core generation loop mapping exactly to Meta's batching implementation.
"""
function generate(
    pipeline::LlamaPipeline,
    ps::NamedTuple,
    st::NamedTuple,
    prompt_tokens::Vector{Vector{Int}};
    max_gen_len::Int,
    temperature::Float64 = 0.6,
    top_p::Float64 = 0.9,
    echo::Bool = false
)
    bsz = length(prompt_tokens)
    max_batch_size = pipeline.model.tok_embeddings.in_dims # Fallback check bound if needed
    
    min_prompt_len = minimum(length(t) for t in prompt_tokens)
    max_prompt_len = maximum(length(t) for t in prompt_tokens)
    
    # Meta layout match: total allocations capped at max_seq_len limit
    total_len = max_gen_len + max_prompt_len
    
    # Pre-allocate token grid: shaped as (seq_len, batch_size) for Julia column-major layout
    tokens = fill(pipeline.pad_id, total_len, bsz)
    for (k, t) in enumerate(prompt_tokens)
        tokens[1:length(t), k] .= t
    end
    
    prev_pos = 0
    eos_reached = fill(false, bsz)
    
    # Construct a mask tracking where prompt tokens reside vs generated spots
    input_text_mask = tokens .!= pipeline.pad_id
    
    # Active reference state container for Lux functional mutations
    current_st = st
    
    # Autoregressive decoding loop matching cur_pos indexing bounds
    for cur_pos in (min_prompt_len + 1):total_len
        # Slice out processing window segment
        # In Julia, 1-based indexing means slicing from prev_pos+1 to cur_pos-1
        token_slice = tokens[(prev_pos + 1):(cur_pos - 1), :]
        
        # Forward pass evaluation
        t0 = time()
        model_input = token_slice .+ 1
        logits, current_st = pipeline.model((model_input, prev_pos + 1), ps, current_st)
        println("Forward pass time: ", round(time() - t0, digits=4), " seconds")
        # Extract tail logits for the last token position -> (vocab_size, batch_size)
        last_step_logits = logits[:, end, :]
        
        # Generate token selection per batch item
        next_token = Vector{Int}(undef, bsz)
        if temperature > 0.0
            # Perform logit scaling and nucleus sampling
            probs = softmax(last_step_logits ./ Float32(temperature), dims=1)
            next_token .= sample_top_p(probs, top_p) .- 1
        else
            # Greedy decoding selection path
            for b in 1:bsz
                next_token[b] = argmax(last_step_logits[:, b]) -1
            end
        end
        
        # Mask conditioning: only substitute if the location isn't a pre-existing prompt token
        for b in 1:bsz
            if input_text_mask[cur_pos, b]
                next_token[b] = tokens[cur_pos, b]
            else
                tokens[cur_pos, b] = next_token[b]
            end
            
            # Update batch item termination status
            if !input_text_mask[cur_pos, b] && (next_token[b] in pipeline.stop_tokens)
                eos_reached[b] = true
            end
        end

        for b in 1:bsz
            if !input_text_mask[cur_pos, b] && !eos_reached[b]
                try
                    token_str = decode(pipeline.tokenizer, Int32.([tokens[cur_pos, b]]); skip_special=true)
                    print("[seq $b] ", token_str, "\n")
                    flush(stdout)
                catch e
                    print("[seq $b] [", tokens[cur_pos, b], "] (decode error: ", e, ")\n")
                    flush(stdout)
                end
            end
        end
        
        prev_pos = cur_pos - 1
        if all(eos_reached)
            break
        end
    end
    
    # Post-processing slice processing out responses
    out_tokens = Vector{Vector{Int}}()
    for i in 1:bsz
        start_idx = echo ? 1 : length(prompt_tokens[i]) + 1
        end_idx = min(total_len, length(prompt_tokens[i]) + max_gen_len)
        
        toks = tokens[start_idx:end_idx, i]
        
        # Truncate string representations instantly if any stop token boundary occurs
        for stop_t in pipeline.stop_tokens
            idx = findfirst(x -> x == stop_t, toks)
            if idx !== nothing
                toks = toks[1:(idx - 1)]
            end
        end
        push!(out_tokens, toks)
    end
    
    return out_tokens, current_st
end

# --------------------------------------------------------------------
# 3. High-level API Completion Implementations
# --------------------------------------------------------------------
"""
    text_completion(pipeline, ps, st, prompts; temperature, top_p, max_gen_len, echo)
    
Text completion wrapper mapping input arrays to active generative tokens.
"""
function text_completion(
    pipeline::LlamaPipeline,
    ps::NamedTuple,
    st::NamedTuple,
    prompts::Vector{String};
    temperature::Float64 = 0.2,
    top_p::Float64 = 0.9,
    max_gen_len::Int = 50,
    echo::Bool = false
)
    # Target translation logic: Assuming tokenizer has an encode mapping method
    # e.g., prompt_tokens = [encode(pipeline.tokenizer, p, bos=true, eos=false) for p in prompts]
    # For standalone structure mock evaluation:
    prompt_tokens = [[12, 45, 99], [88, 104]] # Mock tokens placeholder matching input lists
    
    generation_tokens, updated_st = generate(
        pipeline, ps, st, prompt_tokens;
        max_gen_len=max_gen_len, temperature=temperature, top_p=top_p, echo=echo
    )
    
    # Reassemble tokens array output into direct clear strings
    # results = [decode(pipeline.tokenizer, t) for t in generation_tokens]
    return generation_tokens, updated_st
end