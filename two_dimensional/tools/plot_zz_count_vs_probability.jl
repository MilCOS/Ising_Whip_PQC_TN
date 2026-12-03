using CairoMakie
using JLD2

const SYSTEM_SIZES = (10, 20, 30, 40, 50)
const NOISE_MODES = ("fixed10", "probability10")
# const CURVE_COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00")
const CURVE_COLORS = cgrad(:viridis, length(SYSTEM_SIZES); categorical=true)

function usage()
  println("""
Usage:
  julia --project=. two_dimensional/tools/plot_zz_count_vs_probability.jl [options]

Options:
  --input-dir=DIR  directory containing fixed10/ and probability10/
                   default: two_dimensional/data/noise/constant_vs_probability
  --output=FILE    output PNG; a PDF with the same stem is also saved
                   default: two_dimensional/tools/zz_count_vs_probability.png

Both --name=VALUE and --name VALUE are accepted.
""")
end

function parse_options(args)
  any(arg -> arg in ("-h", "--help"), args) && (usage(); exit())
  options = Dict(
    "input-dir" => joinpath(@__DIR__, "..", "data", "noise", "constant_vs_probability"),
    "output" => joinpath(@__DIR__, "zz_count_vs_probability.png"),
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
  input_dir = abspath(options["input-dir"])
  output = abspath(options["output"])
  isdir(input_dir) || error("Input directory does not exist: $input_dir")
  lowercase(splitext(output)[2]) == ".png" || error("--output must end in .png")
  return (; input_dir, output)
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
    required = ("L", "saved_thetas", "saved_sigmas", "saved_zz_mean",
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
    mode == "fixed10" && gate_count != 10 &&
      error("Expected 10 selected noise gates in $path; found $gate_count")
    return (; theta, zz=vec(zz), gate_count, path)
  end
end

function plot_comparison(options)
  curves = Dict{Tuple{String,Int},Any}()
  reference_theta = nothing
  for mode in NOISE_MODES, L in SYSTEM_SIZES
    curve = load_curve(find_result(options.input_dir, mode, L), L, mode)
    if isnothing(reference_theta)
      reference_theta = curve.theta
    else
      length(curve.theta) == length(reference_theta) &&
        all(isapprox.(curve.theta, reference_theta; atol=1e-12)) ||
        error("Theta grids differ between input files")
    end
    curves[(mode, L)] = curve
    println("Loaded $mode L=$L: $(curve.gate_count) noise gates")
  end

  figure = Figure(size=(1200, 490), fontsize=17)
  axes = (
    Axis(figure[1, 1]; title="(a) Fixed number: 10 noise gates",
         xlabel="θ / π", ylabel="Terminal ⟨ZZ⟩",
         xgridvisible=false, ygridvisible=false),
    Axis(figure[1, 2]; title="(b) Gate probability: 10%",
         xlabel="θ / π", ylabel="Terminal ⟨ZZ⟩",
         xgridvisible=false, ygridvisible=false),
  )

  for (axis, mode) in zip(axes, NOISE_MODES)
    for (index, L) in enumerate(SYSTEM_SIZES)
      curve = curves[(mode, L)]
      lines!(axis, curve.theta, curve.zz;
             color=CURVE_COLORS[index], linewidth=2.6,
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
