# tokenizer.jl
# Pure Julia Byte-Level Tiktoken Tokenizer for Llama 3.2 3B
# Matches tokenizer.model binary rules bit-for-bit.


using Base64

# ─────────────────────────────────────────────
# 1. DATA STRUCTURES
# ─────────────────────────────────────────────

struct Tokenizer
    vocab          :: Dict{Vector{UInt8}, Int32}  # Raw byte sequence → ID
    id_to_bytes    :: Dict{Int32, Vector{UInt8}}  # ID → Raw byte sequence
    special_tokens :: Dict{String, Int32}         # Special string → ID
    pat            :: Regex                       # Pre-tokenization splitter
end

# ─────────────────────────────────────────────
# 2. LOAD TOKENIZER FROM BINARY tokenizer.model
# ─────────────────────────────────────────────

function load_meta_tokenizer(path::String = "tokenizer.model") :: Tokenizer
    @assert isfile(path) "tokenizer.model not found at: $path"
    
    vocab       = Dict{Vector{UInt8}, Int32}()
    id_to_bytes = Dict{Int32, Vector{UInt8}}()
    
    # Read Meta's base64-encoded priority ranks
    open(path, "r") do file
        for (rank, line) in enumerate(eachline(file))
            parts = split(line, " ")
            length(parts) != 2 && continue
            
            byte_seq = Base64.base64decode(string(parts[1]))
            token_id = Int32(rank - 1)
            
            vocab[byte_seq] = token_id
            id_to_bytes[token_id] = byte_seq
        end
    end
    
    # 1. Base explicit named structural tokens
    named_specials = [
    "<|begin_of_text|>",           # 128000
    "<|end_of_text|>",             # 128001
    "<|reserved_special_token_0|>",# 128002
    "<|reserved_special_token_1|>",# 128003
    "<|finetune_right_pad_id|>",   # 128004  ← new in 3.1/3.2
    "<|step_id|>",                 # 128005  ← new
    "<|start_header_id|>",         # 128006
    "<|end_header_id|>",           # 128007
    "<|eom_id|>",                  # 128008  ← new (end of message)
    "<|eot_id|>",                  # 128009
    "<|python_tag|>",              # 128010  ← new
    "<|image|>",                   # 128011  ← 3.2 only, harmless to include for text
]

    # reserved tokens continue numbering from 2, not 5
    for i in 0:(256 - length(named_specials) - 1)
        push!(named_specials, "<|reserved_special_token_$(2+i)|>")
    end

    
    special_map = Dict{String, Int32}()
    base_vocab_count = Int32(128000)
    
    # 3. Register every token up to ID 128255
    for (i, token_name) in enumerate(named_specials)
        target_id = base_vocab_count + Int32(i - 1)
        special_map[token_name] = target_id
        
        token_bytes = collect(codeunits(token_name))
        vocab[token_bytes] = target_id
        id_to_bytes[target_id] = token_bytes
    end
    
    # Canonical Llama 3 pre-tokenization regex
    pat = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    # This regex prevents the tokenizer from merging characters across semantic boundaries. For instance, spaces are processed separately from letters, and punctuation cannot be merged with digits. This keeps the vocabulary clean and prevents nonsensical cross-category merges.
    return Tokenizer(vocab, id_to_bytes, special_map, pat)
end

# ─────────────────────────────────────────────
# 3. NATIVE BYTE-LEVEL BPE CORE
# ─────────────────────────────────────────────

function bpe_encode_bytes(raw_bytes::Vector{UInt8}, tkr::Tokenizer) :: Vector{Int32}
    # Tiktoken Rule #1: If the chunk matches a vocabulary entry natively, return immediately
    haskey(tkr.vocab, raw_bytes) && return [tkr.vocab[raw_bytes]]
    
    # Otherwise, explode into individual single-byte sub-arrays
    symbols = [UInt8[b] for b in raw_bytes]
    
    while true
        best_pair = nothing
        best_rank = typemax(Int32)
        
        # Look for the adjacent byte combination with the highest priority rank
        for i in 1:(length(symbols) - 1)
            combined = vcat(symbols[i], symbols[i+1])
            rank = get(tkr.vocab, combined, nothing)
            if rank !== nothing && rank < best_rank
                best_rank = rank
                best_pair = (i, combined)
            end
        end
        
        # Stop looping if no valid merge combinations are found
        best_pair === nothing && break
        
        # Execute the byte array merge update
        idx, merged_bytes = best_pair
        new_symbols = Vector{UInt8}[]
        k = 1
        while k <= length(symbols)
            if k == idx
                push!(new_symbols, merged_bytes)
                k += 2
            else
                push!(new_symbols, symbols[k])
                k += 1
            end
        end
        symbols = new_symbols
    end
    
    return Int32[tkr.vocab[sym] for sym in symbols]
end

# ─────────────────────────────────────────────
# 4. ENCODE & SAFETY PARTITIONS
# ─────────────────────────────────────────────

function encode(tkr::Tokenizer, text::String; add_bos::Bool = true, add_eos::Bool = false) :: Vector{Int32}
    ids = Int32[]
    add_bos && push!(ids, tkr.special_tokens["<|begin_of_text|>"])
    
    # Isolate and extract special structural tags safely
    special_pat = Regex(join((replace(s, r"([\[\]\(\)\{\}\.\+\*\?\^\$\|\\])" => s"\\\1") for s in keys(tkr.special_tokens)), "|"))
    
    pos = 1
    while true
        m = match(special_pat, text, pos)
        if m === nothing
            append!(ids, _encode_normal_text(text[pos:end], tkr))
            break
        end
        
        before = text[pos:prevind(text, m.offset)]
        !isempty(before) && append!(ids, _encode_normal_text(before, tkr))
        
        push!(ids, tkr.special_tokens[m.match])
        pos = m.offset + ncodeunits(m.match)
    end
    
    add_eos && push!(ids, tkr.special_tokens["<|end_of_text|>"])
    return ids
end

function _encode_normal_text(text::String, tkr::Tokenizer) :: Vector{Int32}
    ids = Int32[]
    for chunk in _split_whitespaces_or_nonwhitespaces(text, 25000)
        for m in eachmatch(tkr.pat, chunk)
            byte_buffer = collect(codeunits(m.match))
            append!(ids, bpe_encode_bytes(byte_buffer, tkr))
        end
    end
    return ids
end

function _split_whitespaces_or_nonwhitespaces(s::String, max_len::Int)
    isempty(s) && return String[]
    slices = String[]
    start_idx = 1
    current_is_space = isspace(s[1])
    current_len = 0

    for (i, c) in pairs(s)
        c_space = isspace(c)
        if current_is_space != c_space
            # transition: just reset the run tracker, do NOT split here
            current_is_space = c_space
            current_len = 1
        else
            current_len += 1
            if current_len > max_len
                push!(slices, s[start_idx:prevind(s, i)])
                start_idx = i
                current_len = 1
            end
        end
    end
    push!(slices, s[start_idx:end])
    return slices
end

# ─────────────────────────────────────────────
# 5. DECODE
# ─────────────────────────────────────────────

function decode(tkr::Tokenizer, ids::Vector{Int32}; skip_special::Bool = true) :: String
    master_bytes = UInt8[]
    
    for id in ids
        # Extract special tokens immediately by string mapping
        is_special = false
        for (tok_str, tok_id) in tkr.special_tokens
            if id == tok_id
                is_special = true
                !skip_special && append!(master_bytes, codeunits(tok_str))
                break
            end
        end
        is_special && continue
        
        # Append base dictionary bytes directly to memory array
        if haskey(tkr.id_to_bytes, id)
            append!(master_bytes, tkr.id_to_bytes[id])
        end
    end
    
    return String(master_bytes)
end

# export Tokenizer, load_meta_tokenizer, encode, decode

# end # module LlamaTokenizer