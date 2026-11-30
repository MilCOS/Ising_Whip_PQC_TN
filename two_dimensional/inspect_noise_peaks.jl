using CairoMakie
using JLD2
using Printf

function usage()
  println("""
Usage:
  julia --project=. two_dimensional/inspect_noise_peaks.jl [options]

  --rzy-input=FILE   default: data/noise/merged/L100_rzy_merged.jld2 beside this script
  --ry-input=FILE    default: data/noise/merged/L100_ry_merged.jld2 beside this script
  --output=FILE.png  default: data/noise/merged/L100_zz_noise_peaks.png

Both --name=VALUE and --name VALUE are accepted. A JLD2 peak table is saved
beside the PNG, including fit coefficients and residuals. The figure shows
peak height versus noise with H=H0-B*(sigma/pi)^p and sampled peak
position versus noise. Peak height is max_theta(saved_zz_mean), without fitting or
interpolation; the corresponding sampled theta is recorded. Equal maxima
use the smallest theta. No averaging of realization-wise maxima is done.
""")
end

function parse_peak_options(args)
  any(arg -> arg in ("-h", "--help"), args) && (usage(); exit())
  directory = joinpath(@__DIR__, "data", "noise", "merged")
  options = Dict(
    "rzy-input" => joinpath(directory, "L100_rzy_merged.jld2"),
    "ry-input" => joinpath(directory, "L100_ry_merged.jld2"),
    "output" => joinpath(directory, "L100_zz_noise_peaks.png"),
  )
  i = 1
  while i <= length(args)
    startswith(args[i], "--") || error("Expected an option; use --help")
    pair = split(args[i][3:end], "="; limit=2)
    name = pair[1]
    haskey(options, name) || error("Unknown option --$name")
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
  return Dict(key => abspath(value) for (key, value) in options)
end

function extract_noise_peaks(path, expected_channel)
  data = load(path)
  for key in ("L", "saved_thetas", "saved_sigmas", "saved_zz_mean")
    haskey(data, key) || error("Missing $key in $path")
  end
  # Legacy RZY-only files predate explicit channel metadata.
  channel = String(get(data, "saved_noise_channel", get(data, "noise_channel", "rzy")))
  channel == expected_channel || error("Expected $expected_channel data, found $channel in $path")
  legacy_ry_sigma = get(data, "saved_ry_sigma", get(data, "ry_sigma", 0.0))
  iszero(legacy_ry_sigma) || error("Combined RZY/RY noise file is not a pure-channel scan")
  thetas = Float64.(data["saved_thetas"])
  sigmas = Float64.(data["saved_sigmas"])
  values = data["saved_zz_mean"]
  !isempty(thetas) && !isempty(sigmas) || error("Empty theta or sigma grid")
  size(values) == (length(sigmas), length(thetas)) || error("Incompatible ZZ array shape")
  all(isfinite, values) && all(isfinite, thetas) && all(isfinite, sigmas) ||
    error("Non-finite input data")
  theta_order = sortperm(thetas)
  sigma_order = sortperm(sigmas)
  heights = Float64[]
  locations = Float64[]
  indices = Int[]
  neighbour_thetas = Tuple{Float64,Float64}[]
  for sigma_id in sigma_order
    height, ordered_index = findmax(values[sigma_id, theta_order])
    index = theta_order[ordered_index]
    push!(heights, height)
    push!(locations, thetas[index])
    push!(indices, index)
    push!(neighbour_thetas, (thetas[theta_order[max(1, ordered_index - 1)]],
                             thetas[theta_order[min(length(thetas), ordered_index + 1)]]))
    if index in (first(theta_order), last(theta_order))
      @warn "Maximum lies at theta scan endpoint" channel sigma_pi=sigmas[sigma_id]/pi
    end
  end
  return (; L=Int(data["L"]), channel, source=abspath(path),
          sigmas=sigmas[sigma_order], peak_heights=heights, peak_thetas=locations,
          peak_theta_indices=indices, peak_neighbour_thetas=neighbour_thetas,
          theta_range=extrema(thetas),
          nrealizations=get(data, "nrealizations", missing))
end

# H0 is fixed to the measured clean peak. Each candidate has one fitted
# nonnegative coefficient A and is fitted by unweighted least squares in H.
function peak_model(model, x, baseline, coefficient)
  model == "linear" && return baseline * (1 - coefficient * x)
  model == "quadratic" && return baseline * (1 - coefficient * x^2)
  model == "gaussian" && return baseline * exp(-coefficient * x^2)
  model == "lorentzian" && return baseline / (1 + coefficient * x^2)
  error("Unknown model $model")
end

function fit_peak_models(result)
  x = result.sigmas ./ pi
  clean = findfirst(iszero, x)
  isnothing(clean) && error("A sigma=0 point is required to fix the clean peak height")
  count(>(0), x) >= 2 || error("At least two positive noise strengths are needed for fitting")
  baseline = result.peak_heights[clean]
  baseline > 0 || error("Clean peak height must be positive")
  fits = NamedTuple[]
  for model in ("linear", "quadratic", "gaussian", "lorentzian")
    loss(a) = sum(abs2, peak_model.(model, x, baseline, a) .- result.peak_heights)
    # Bracket a minimum, then use a bounded golden-section search.
    lower, upper = 0.0, 1.0
    while loss(2upper) < loss(upper)
      upper *= 2
      upper < 1e12 || error("No finite fit minimum found for $model")
    end
    upper *= 2
    ratio = (sqrt(5.0) - 1) / 2
    left = upper - ratio * (upper - lower)
    right = lower + ratio * (upper - lower)
    for _ in 1:160
      if loss(left) < loss(right)
        upper, right = right, left
        left = upper - ratio * (upper - lower)
      else
        lower, left = left, right
        right = lower + ratio * (upper - lower)
      end
    end
    coefficient = (lower + upper) / 2
    loss(0.0) < loss(coefficient) && (coefficient = 0.0)
    residuals = peak_model.(model, x, baseline, coefficient) .- result.peak_heights
    push!(fits, (; model, coefficient, baseline, rmse=sqrt(sum(abs2, residuals) / length(x)),
                  max_abs_residual=maximum(abs, residuals), residuals))
  end
  sort!(fits; by=fit -> fit.rmse)
  return fits
end

function fit_power_loss(result)
  x = result.sigmas ./ pi
  baseline = result.peak_heights[findfirst(iszero, x)]
  positive = findall(>(0), x)
  length(positive) >= 3 || error("Power-law fitting requires at least three positive strengths")
  xp = x[positive]
  loss_values = baseline .- result.peak_heights[positive]
  all(>(0), loss_values) || error("Power-loss fit requires positive peak losses")
  scale = maximum(xp)
  # For a fixed p the amplitude is a linear least-squares coefficient.
  amplitude(p) = begin
    basis = (xp ./ scale) .^ p
    sum(basis .* loss_values) / sum(abs2, basis)
  end
  objective(p) = sum(abs2, amplitude(p) .* (xp ./ scale) .^ p .- loss_values)
  grid = collect(range(0.05, 10.0; length=400))
  best = argmin(objective.(grid))
  best in (1, length(grid)) && error("Power exponent optimum lies outside search interval (0.05,10)")
  lower, upper = grid[best-1], grid[best+1]
  for _ in 1:120
    a, b = lower + (upper-lower)/3, upper - (upper-lower)/3
    objective(a) < objective(b) ? (upper = b) : (lower = a)
  end
  exponent = (lower + upper) / 2
  coefficient = amplitude(exponent) / scale^exponent
  residuals = baseline .- coefficient .* x .^ exponent .- result.peak_heights
  # This alternative weights relative errors in the loss, rather than
  # absolute errors in peak height. Record it as a sensitivity check.
  logx, logloss = log.(xp), log.(loss_values)
  centered_x = logx .- sum(logx)/length(logx)
  centered_y = logloss .- sum(logloss)/length(logloss)
  log_loss_exponent = sum(centered_x .* centered_y) / sum(abs2, centered_x)
  local_exponents = diff(logloss) ./ diff(logx)
  return (; model="power_loss", baseline, coefficient, exponent, residuals,
          rmse=sqrt(sum(abs2, residuals)/length(x)), log_loss_exponent, local_exponents,
          formula="H=H0-B*x^p; x=sigma/pi", exponent_search_interval=(0.05, 10.0))
end

function inspect_noise_peaks(options)
  rzy = extract_noise_peaks(options["rzy-input"], "rzy")
  ry = extract_noise_peaks(options["ry-input"], "ry")
  rzy.L == ry.L || error("System sizes differ")
  output = options["output"]
  lowercase(splitext(output)[2]) == ".png" || error("--output must end in .png")
  table_path = splitext(output)[1] * ".jld2"
  if output in (rzy.source, ry.source) || table_path in (rzy.source, ry.source)
    error("Output must not overwrite an input file")
  end

  fits = Dict("rzy" => fit_peak_models(rzy), "ry" => fit_peak_models(ry))
  power_fits = Dict("rzy" => fit_power_loss(rzy), "ry" => fit_power_loss(ry))
  figure = Figure(size=(1200, 480), fontsize=17)
  axis = Axis(figure[1, 1]; xlabel="Noise strength sigma / pi",
              ylabel="Peak terminal <ZZ>", title="(a) L = $(rzy.L): peak height",
              xgridvisible=false, ygridvisible=false)
  position_axis = Axis(figure[1, 2]; xlabel="Noise strength sigma / pi",
              ylabel="theta_peak / pi", title="(b) Sampled peak position",
              xgridvisible=false, ygridvisible=false)
  hlines!(position_axis, [-0.25]; color=:gray, linestyle=:dot, linewidth=1.5)
  for (result, color, marker) in ((rzy, :royalblue, :circle), (ry, :darkorange, :rect))
    channel = uppercase(result.channel)
    fit = power_fits[result.channel]
    curve_x = range(0, maximum(result.sigmas ./ pi); length=300)
    lines!(axis, curve_x, fit.baseline .- fit.coefficient .* curve_x .^ fit.exponent;
           color, linestyle=:dash, linewidth=2,
           label=@sprintf("%s power fit: p=%.3f", channel, fit.exponent))
    scatter!(axis, result.sigmas ./ pi, result.peak_heights;
             color, marker, markersize=11, label="$channel data")
    scatterlines!(position_axis, result.sigmas ./ pi, result.peak_thetas ./ pi;
                  color, marker, markersize=result.channel == "rzy" ? 13 : 8,
                  linewidth=2, label="$channel noise")
  end
  linkxaxes!(axis, position_axis)
  axislegend(axis; position=:lb, framevisible=false, labelsize=13)
  axislegend(position_axis; position=:lb, framevisible=false, labelsize=13)
  text!(position_axis, 0.04, 0.95; space=:relative,
        text="Sampled maxima; no peak interpolation", fontsize=13, align=(:left, :top))
  mkpath(dirname(output))
  save(output, figure)
  jldsave(table_path; L=rzy.L, rzy, ry, fits, power_fits,
          fit_definition="H0 fixed to clean peak; unweighted least squares in peak height; x=sigma/pi",
          peak_definition="maximum of saved_zz_mean over sampled theta; no interpolation",
          peak_tie_policy="smallest theta")
  println("channel  sigma/pi       peak ZZ            peak theta/pi")
  for result in (rzy, ry), i in eachindex(result.sigmas)
    @printf("%-7s  %-12.6g   %.12g     %.12g\n", uppercase(result.channel),
            result.sigmas[i] / pi, result.peak_heights[i], result.peak_thetas[i] / pi)
  end
  println("\nOne-parameter fits, H0 fixed to clean peak, x=sigma/pi:")
  println("linear H0*(1-A*x); quadratic H0*(1-A*x^2); " *
          "gaussian H0*exp(-A*x^2); lorentzian H0/(1+A*x^2)")
  for channel in ("rzy", "ry"), fit in fits[channel]
    @printf("%-3s %-12s A=%.9g  RMSE=%.6g\n", uppercase(channel),
            fit.model, fit.coefficient, fit.rmse)
  end
  println("\nTwo-parameter power-loss fits, H=H0-B*x^p, x=sigma/pi:")
  for channel in ("rzy", "ry")
    fit = power_fits[channel]
    @printf("%s B=%.9g p=%.9g RMSE=%.6g; log-loss fit p=%.6g\n",
            uppercase(channel), fit.coefficient, fit.exponent, fit.rmse, fit.log_loss_exponent)
    println("  adjacent-point effective exponents: ", fit.local_exponents)
  end
  println("Saved plot: $output")
  println("Saved peaks and positions: $table_path")
  return (; output, table_path, rzy, ry, fits, power_fits)
end

if abspath(PROGRAM_FILE) == @__FILE__
  inspect_noise_peaks(parse_peak_options(ARGS))
end
