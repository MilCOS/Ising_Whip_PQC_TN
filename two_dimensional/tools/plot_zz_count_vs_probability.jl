using CairoMakie
using JLD2

const DEFAULT_SYSTEM_SIZES = "10,20,30,40,50"
const DEFAULT_NOISE_MODES = "fixed10,probability10"

function usage()
  println("""
Usage:
  julia --project=. two_dimensional/tools/plot_zz_count_vs_probability.jl [options]

Options:
  --input-dir=DIR  directory containing the selected noise-mode subdirectories
                   default: two_dimensional/data/noise/constant_vs_probability
  --system-sizes=LIST  comma-separated L values; default: $DEFAULT_SYSTEM_SIZES
  --noise-modes=LIST   two comma-separated modes; default: $DEFAULT_NOISE_MODES
                       modes have names fixedN or probabilityP
  --output=FILE    output PNG; a PDF with the same stem is also saved
                   default: tools/zz_count_vs_probability.png for the original
                   modes, or tools/zz_MODE1_vs_MODE2.png for other modes

Both --name=VALUE and --name VALUE are accepted.

Example for the new data:
  julia --project=. two_dimensional/tools/plot_zz_count_vs_probability.jl \
    --system-sizes=10,20,30,40,50,60,80 \
    --noise-modes=fixed9,probability5
""")
end

function mode_title(mode)
  fixed = match(r"^fixed([0-9]+)$", mode)
  if !isnothing(fixed)
    count = parse(Int, fixed.captures[1])
    count >= 1 || error("Fixed gate count must be positive: $mode")
    return "Fixed number: $count noise gates"
  end
  probability = match(r"^probability([0-9]+)$", mode)
  if !isnothing(probability)
    percent = parse(Int, probability.captures[1])
    0 <= percent <= 100 || error("Gate probability must be 0–100%: $mode")
    return "Gate probability: $percent%"
  end
  error("Unsupported noise mode '$mode'; use fixedN or probabilityP")
end

function parse_options(args)
  any(arg -> arg in ("-h", "--help"), args) && (usage(); exit())
  options = Dict{String,Union{Nothing,String}}(
    "input-dir" => joinpath(@__DIR__, "..", "data", "noise", "constant_vs_probability"),
    "system-sizes" => DEFAULT_SYSTEM_SIZES,
    "noise-modes" => DEFAULT_NOISE_MODES,
    "output" => nothing,
  )
  index = 1
  while index <= length(args)
    argument = args[index]
    startswith(argument, "--") || error("Unknown argument '$argument'. Use --help.")
    parts = split(argument[3:end], "="; limit=2)
    name = parts[1]
    haskey(options, name) || error("Unknown option --$name. Use --help.")
    if length(parts) == 2
      options[name] = parts[2]
    else
      index += 1
      index <= length(args) && !startswith(args[index], "--") ||
        error("--$name requires a value")
      options[name] = args[index]
    end
    isempty(options[name]) && error("--$name requires a value")
    index += 1
  end
  system_sizes = parse.(Int, strip.(split(options["system-sizes"], ",")))
  isempty(system_sizes) && error("--system-sizes requires at least one L")
  all(>=(2), system_sizes) || error("All system sizes must be at least 2")
  length(unique(system_sizes)) == length(system_sizes) ||
    error("--system-sizes contains duplicates")
  noise_modes = String.(strip.(split(options["noise-modes"], ",")))
  length(noise_modes) == 2 || error("--noise-modes requires exactly two modes")
  length(unique(noise_modes)) == 2 || error("--noise-modes contains duplicates")
  mode_title.(noise_modes)
  input_dir = abspath(options["input-dir"])
  output_name = if isnothing(options["output"])
    noise_modes == ["fixed10", "probability10"] ?
      "zz_count_vs_probability.png" : "zz_$(join(noise_modes, "_vs_")).png"
  else
    options["output"]
  end
  output = abspath(isnothing(options["output"]) ? joinpath(@__DIR__, output_name) : output_name)
  isdir(input_dir) || error("Input directory does not exist: $input_dir")
  lowercase(splitext(output)[2]) == ".png" || error("--output must end in .png")
  return (; input_dir, output, system_sizes, noise_modes)
end

function find_result(input_dir, mode, L)
  mode_dir = joinpath(input_dir, mode)
  isdir(mode_dir) || error("Missing input directory: $mode_dir")
  prefix = "peps_whip_noise_L$(L)_"
  matches = filter(path -> startswith(basename(path), prefix) &&
                           endswith(lowercase(path), ".jld2"),
                   readdir(mode_dir; join=true))
  length(matches) == 1 ||
    error("Expected one L=$L result in $mode_dir; found $(length(matches))")
  return only(matches)
end

function load_curve(path, expected_L, mode)
  return jldopen(path, "r") do data
    required = ("L", "chi", "saved_thetas", "saved_sigmas", "saved_zz_mean",
                "saved_selected_gate_ids", "saved_noise_channel")
    missing = filter(key -> !haskey(data, key), required)
    isempty(missing) || error("Missing datasets $(join(missing, ", ")) in $path")

    L = Int(data["L"])
    L == expected_L || error("Expected L=$expected_L, found L=$L in $path")
    String(data["saved_noise_channel"]) == "rzy" ||
      error("Expected RZY noise in $path")
    sigmas = Float64.(data["saved_sigmas"])
    length(sigmas) == 1 && isapprox(only(sigmas) / pi, 0.1; atol=1e-12) ||
      error("Expected only sigma/pi=0.1 in $path")

    theta = Float64.(data["saved_thetas"]) ./ pi
    zz = Matrix{Float64}(data["saved_zz_mean"])
    size(zz) == (1, length(theta)) ||
      error("Unexpected saved_zz_mean shape $(size(zz)) in $path")
    all(isfinite, theta) && all(isfinite, zz) || error("Non-finite data in $path")
    all(>(0), diff(theta)) || error("Theta points are not strictly increasing in $path")

    gate_count = length(data["saved_selected_gate_ids"])
    gate_count > 0 || error("No selected noise gates in $path")
    fixed = match(r"^fixed([0-9]+)$", mode)
    if !isnothing(fixed)
      expected_count = parse(Int, fixed.captures[1])
      gate_count == expected_count ||
        error("Expected $expected_count selected noise gates in $path; found $gate_count")
    end
    chi = Int(data["chi"])
    return (; theta, zz=vec(zz), gate_count, chi, path)
  end
end

function plot_comparison(options)
  curves = Dict{Tuple{String,Int},Any}()
  reference_theta = nothing
  reference_chi = nothing
  for mode in options.noise_modes, L in options.system_sizes
    curve = load_curve(find_result(options.input_dir, mode, L), L, mode)
    if isnothing(reference_theta)
      reference_theta = curve.theta
    else
      length(curve.theta) == length(reference_theta) &&
        all(isapprox.(curve.theta, reference_theta; atol=1e-12)) ||
        error("Theta grids differ between input files")
    end
    if isnothing(reference_chi)
      reference_chi = curve.chi
    else
      curve.chi == reference_chi || error("Bond dimensions differ between input files")
    end
    curves[(mode, L)] = curve
    println("Loaded $mode L=$L: $(curve.gate_count) noise gates")
  end

  figure = Figure(size=(1200, 490), fontsize=17)
  axes = [Axis(figure[1, index];
               title="($(Char('a' + index - 1))) $(mode_title(mode))",
               xlabel="θ / π", ylabel="Terminal ⟨ZZ⟩",
               xgridvisible=false, ygridvisible=false)
          for (index, mode) in enumerate(options.noise_modes)]
  colors = cgrad(:viridis, length(options.system_sizes); categorical=true)

  for (axis, mode) in zip(axes, options.noise_modes)
    for (index, L) in enumerate(options.system_sizes)
      curve = curves[(mode, L)]
      lines!(axis, curve.theta, curve.zz;
             color=colors[index], linewidth=2.6,
             label="L = $L (n = $(curve.gate_count))")
    end
    xlims!(axis, -0.5, 0.0)
    ylims!(axis, 0.0, 1.05)
    axislegend(axis; position=:rt, framevisible=false, labelsize=13)
  end
  linkxaxes!(axes...)
  linkyaxes!(axes...)

  mkpath(dirname(options.output))
  pdf_output = splitext(options.output)[1] * ".pdf"
  save(options.output, figure)
  save(pdf_output, figure)
  println("Saved plot: $(options.output)")
  println("Saved plot: $pdf_output")
  return (; png=options.output, pdf=pdf_output)
end

if abspath(PROGRAM_FILE) == @__FILE__
  plot_comparison(parse_options(ARGS))
end
