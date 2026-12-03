using JLD2
using Printf

# Only these arrays have a theta axis; noise draws/angles do not.
const THETA_AXES = Dict(
  "saved_zz_samples" => 2,
  "saved_zz_mean" => 2,
  "saved_zz_sem" => 2,
  "saved_edge_local_samples" => 3,
  "saved_edge_samples" => 3,
  "saved_edge_mean" => 3,
  "saved_edge_sem" => 3,
)
const SAMPLING_KEYS = Set([
  "saved_thetas", "theta_sampling", "critical_window_pi", "critical_step_pi",
  "total_time_sec",
])

function usage()
  println("""
Usage:
  julia --project=. two_dimensional/merge_noise.jl \\
    --coarse=COARSE.jld2 --fine=FINE.jld2 [--output=MERGED.jld2]

Both --name=VALUE and --name VALUE are accepted. By default, output is
COARSE_merged.jld2. Existing files are never overwritten. Matching theta
points (absolute tolerance 1e-12 in theta/pi) use the fine-file result.
All non-sampling metadata, including selected gates and noise draws, must
match exactly. The output works with both inspect_noise scripts.
""")
end

function parse_merge_options(args)
  any(arg -> arg in ("-h", "--help"), args) && (usage(); exit())
  options = Dict{String,String}()
  i = 1
  while i <= length(args)
    startswith(args[i], "--") || error("Expected --coarse, --fine, or --output")
    pair = split(args[i][3:end], "="; limit=2)
    name = pair[1]
    name in ("coarse", "fine", "output") || error("Unknown option --$name")
    haskey(options, name) && error("Duplicate option --$name")
    if length(pair) == 2
      options[name] = pair[2]
    else
      i += 1
      i <= length(args) && !startswith(args[i], "--") ||
        error("--$name requires a filename")
      options[name] = args[i]
    end
    isempty(options[name]) && error("--$name requires a filename")
    i += 1
  end
  all(k -> haskey(options, k), ("coarse", "fine")) ||
    error("--coarse and --fine are required; use --help")
  coarse = abspath(options["coarse"])
  fine = abspath(options["fine"])
  output = abspath(get(options, "output", splitext(coarse)[1] * "_merged.jld2"))
  return (; coarse, fine, output)
end

function validate_noise_pair(coarse, fine)
  Set(keys(coarse)) == Set(keys(fine)) || error("Input dataset keys differ")
  for key in ("saved_thetas", "saved_sigmas", "saved_zz_mean", "saved_zz_sem",
              "saved_edge_mean", "saved_edge_sem", "saved_edge_operators")
    haskey(coarse, key) || error("Missing required dataset $key")
  end
  for (key, value) in coarse
    if haskey(THETA_AXES, key)
      axis = THETA_AXES[key]
      other = fine[key]
      ndims(value) == ndims(other) && ndims(value) >= axis ||
        error("Incompatible dimensions for $key")
      for dim in 1:ndims(value)
        dim == axis && continue
        size(value, dim) == size(other, dim) || error("Incompatible shape for $key")
      end
      for (data, array) in ((coarse, value), (fine, other))
        size(array, axis) == length(data["saved_thetas"]) ||
          error("Theta dimension mismatch for $key")
        all(isfinite, array) || error("Non-finite values in $key")
      end
    elseif !(key in SAMPLING_KEYS)
      isequal(value, fine[key]) || error("Metadata differs: $key; cannot merge these runs")
    end
  end
  for data in (coarse, fine)
    theta = data["saved_thetas"]
    theta isa AbstractVector && !isempty(theta) && all(isfinite, theta) ||
      error("saved_thetas must be a nonempty finite vector")
    sorted_theta = sort(theta ./ pi)
    all(diff(sorted_theta) .> 1e-12) || error("An input contains duplicate theta points")
  end
end

function merge_noise(coarse_path, fine_path, output_path)
  coarse_path, fine_path, output_path = abspath.((coarse_path, fine_path, output_path))
  isfile(coarse_path) || error("Missing coarse file: $coarse_path")
  isfile(fine_path) || error("Missing fine file: $fine_path")
  realpath(coarse_path) != realpath(fine_path) || error("Inputs must be different files")
  ispath(output_path) && error("Output already exists: $output_path")
  coarse, fine = load(coarse_path), load(fine_path)
  validate_noise_pair(coarse, fine)
  inputs = (coarse, fine)

  # Each retained theta points to one whole source slice, preserving all
  # realizations, local observables, averages, and SEMs together.
  entries = [(theta=Float64(theta), source=source, index=index)
             for source in 1:2 for (index, theta) in enumerate(inputs[source]["saved_thetas"])]
  sort!(entries; by=entry -> entry.theta)
  retained = typeof(entries)()
  overlaps = Tuple{Int,Int}[]
  for entry in entries
    if !isempty(retained) && abs(entry.theta - last(retained).theta) / pi <= 1e-12
      previous = last(retained)
      previous.source != entry.source || error("Ambiguous duplicate theta cluster")
      coarse_entry = previous.source == 1 ? previous : entry
      fine_entry = previous.source == 2 ? previous : entry
      push!(overlaps, (coarse_entry.index, fine_entry.index))
      retained[end] = fine_entry
    else
      push!(retained, entry)
    end
  end

  merged = copy(coarse)
  merged["saved_thetas"] = [entry.theta for entry in retained]
  differences = Dict{String,Float64}()
  for (key, axis) in THETA_AXES
    haskey(coarse, key) || continue
    shape = ntuple(dim -> dim == axis ? length(retained) : size(coarse[key], dim),
                   ndims(coarse[key]))
    result = similar(coarse[key], shape)
    for (index, entry) in enumerate(retained)
      selectdim(result, axis, index) .= selectdim(inputs[entry.source][key], axis, entry.index)
    end
    merged[key] = result
    differences[key] = isempty(overlaps) ? 0.0 : maximum(
      maximum(abs.(selectdim(coarse[key], axis, i) .- selectdim(fine[key], axis, j)))
      for (i, j) in overlaps)
  end
  sampling_keys = ("theta_sampling", "critical_window_pi", "critical_step_pi", "total_time_sec")
  merged["merge_source_sampling"] = [Dict(k => data[k] for k in sampling_keys if haskey(data, k))
                                     for data in inputs]
  for key in ("critical_window_pi", "critical_step_pi")
    delete!(merged, key)
  end
  merged["theta_sampling"] = "merged_coarse_and_fine"
  merged["total_time_sec"] = sum(get(data, "total_time_sec", 0.0) for data in inputs)
  merged["merge_source_files"] = [coarse_path, fine_path]
  merged["merge_source_index"] = [entry.source for entry in retained]
  merged["merge_overlap_policy"] = "prefer_fine"
  merged["merge_theta_atol_pi"] = 1e-12
  merged["merge_overlap_count"] = length(overlaps)
  merged["merge_overlap_max_abs_differences"] = differences
  mkpath(dirname(output_path))
  jldopen(output_path, "w") do file
    for (key, value) in merged
      file[key] = value
    end
  end
  @printf("Merged %d coarse + %d fine - %d overlaps = %d theta points\n",
          length(coarse["saved_thetas"]), length(fine["saved_thetas"]),
          length(overlaps), length(retained))
  println("theta/pi range: ", extrema(merged["saved_thetas"] ./ pi))
  for key in ("saved_zz_mean", "saved_edge_mean")
    @printf("Overlap max |difference|, %s: %.6g\n", key, differences[key])
  end
  println("Saved merged data: $output_path")
  return output_path
end

if abspath(PROGRAM_FILE) == @__FILE__
  options = parse_merge_options(ARGS)
  merge_noise(options.coarse, options.fine, options.output)
end
