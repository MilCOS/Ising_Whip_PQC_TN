using Random

function usage()
    println(stderr, "Usage: julia noise_gate_string.jl L count|probability VALUE SEED")
    println(stderr, "  count: select VALUE distinct gates")
    println(stderr, "  probability: select each gate independently with probability VALUE")
end

function candidate_edges(L::Int)
    L >= 2 || error("L must be at least 2")
    edges = Tuple{Tuple{Int,Int},Tuple{Int,Int}}[]
    for x in 1:L, y in 1:L
        x < L && push!(edges, ((x, y), (x + 1, y)))
        y < L && push!(edges, ((x, y), (x, y + 1)))
    end
    @assert length(edges) == 2L * (L - 1)
    return edges
end

function main(args)
    if length(args) != 4
        usage()
        exit(2)
    end

    L = parse(Int, args[1])
    mode = args[2]
    seed = parse(Int, args[4])
    rng = MersenneTwister(seed)
    edges = candidate_edges(L)

    selected = if mode == "count"
        count = parse(Int, args[3])
        1 <= count <= length(edges) ||
            error("count must be between 1 and $(length(edges))")
        sort!(randperm(rng, length(edges))[1:count])
    elseif mode == "probability"
        probability = parse(Float64, args[3])
        0.0 <= probability <= 1.0 || error("probability must be between 0 and 1")
        findall(_ -> rand(rng) < probability, edges)
    else
        usage()
        error("unknown mode: $mode")
    end

    isempty(selected) && error("no gates selected; choose a different seed or probability")
    gate_strings = ["$(edges[i][1][1]),$(edges[i][1][2])>" *
                    "$(edges[i][2][1]),$(edges[i][2][2])" for i in selected]
    println(join(gate_strings, ";"))
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
