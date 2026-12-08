using CairoMakie

# Reuse the JLD2 validation and command-line options of the ZZ curve plot.
include(joinpath(@__DIR__, "plot_zz_count_vs_probability.jl"))

const CRITICAL_X = -0.25

function curvature_usage()
  println("""
Usage:
  julia --project=. two_dimensional/tools/plot_zz_curvature.jl [options]

Options:
  --input-dir=DIR       directory containing the selected mode subdirectories
  --system-sizes=LIST   comma-separated L values; default: 10,20,30,40,50,60,80
  --noise-modes=LIST    two comma-separated modes; default: fixed9,probability5
  --output=FILE.png     full-range curvature plot; a second critical-point plot and
                        PDF versions are saved with matching filenames

The plotted quantity is the negative centered finite-difference estimate of
d²⟨ZZ⟩/dx², where x=θ/π. Every interior theta point is used, including the
coarse/refined grid transitions. Only the two original endpoints are omitted.
With multiple seed files, curves are seed means and bands are ±1 SEM.
""")
end

function curvature_options(args)
  any(arg -> arg in ("-h", "--help"), args) && (curvature_usage(); exit())
  defaults = [
    "--system-sizes=10,20,30,40,50,60,80",
    "--noise-modes=fixed9,probability5",
    "--output=$(joinpath(@__DIR__, "zz_curvature_fixed9_vs_probability5.png"))",
  ]
  # Explicit arguments are processed last, so they override these defaults.
  return parse_options(vcat(defaults, args))
end

function negative_second_difference(x, values)
  length(x) == length(values) >= 3 ||
    error("At least three matching theta and ZZ values are required")
  curvature = Vector{Float64}(undef, length(x) - 2)
  for i in 2:(length(x) - 1)
    left_step = x[i] - x[i - 1]
    right_step = x[i + 1] - x[i]
    left_step > 0 && right_step > 0 || error("Theta grid must increase")
    left_slope = (values[i] - values[i - 1]) / left_step
    right_slope = (values[i + 1] - values[i]) / right_step
    curvature[i - 1] = -2 * (right_slope - left_slope) / (left_step + right_step)
  end
  return x[2:end-1], curvature
end

function output_pair(path)
  stem = splitext(path)[1]
  return (png=path, pdf=stem * ".pdf")
end

function plot_curvature(options)
  records = Dict{Tuple{String,Int},Any}()
  reference_grid = nothing
  reference_chi = nothing
  all_values = Float64[]

  for mode in options.noise_modes, L in options.system_sizes
    curve = load_ensemble(options.input_dir, mode, L)
    if isnothing(reference_grid)
      reference_grid = curve.theta
      reference_chi = curve.chi
    else
      length(curve.theta) == length(reference_grid) &&
        all(isapprox.(curve.theta, reference_grid; atol=1e-12)) ||
        error("Theta grids differ between input files")
      curve.chi == reference_chi || error("Bond dimensions differ between input files")
    end

    x, d2 = negative_second_difference(curve.theta, curve.zz)
    curvature_by_seed = hcat((negative_second_difference(
      curve.theta, view(curve.zz_by_seed, :, seed_index))[2]
      for seed_index in 1:curve.nseeds)...)
    sem = curve.nseeds == 1 ? zeros(length(d2)) :
          vec(std(curvature_by_seed; dims=2, corrected=true)) ./ sqrt(curve.nseeds)
    center = findfirst(xi -> isapprox(xi, CRITICAL_X; atol=1e-12), x)
    isnothing(center) && error("Critical point x=$CRITICAL_X is absent for $mode L=$L")
    record = (; x, curvature=d2, sem, center=d2[center], center_sem=sem[center],
              gate_counts=curve.gate_counts, nseeds=curve.nseeds)
    records[(mode, L)] = record
    append!(all_values, record.curvature .- record.sem)
    append!(all_values, record.curvature .+ record.sem)
    println("$mode L=$L: -d²⟨ZZ⟩/dx² at x=$CRITICAL_X = " *
            "$(round(record.center; digits=2)) ± $(round(record.center_sem; digits=2)) " *
            "SEM across $(record.nseeds) seed(s)")
  end

  colors = cgrad(:viridis, length(options.system_sizes); categorical=true)
  ylower = min(0.0, minimum(all_values)) * 1.12
  yupper = maximum(all_values) * 1.08
  figure = Figure(size=(1250, 620), fontsize=17)
  Label(figure[0, 1:2], "RZY noise: σ/π = 0.1, χ = $reference_chi; seed mean ± SEM";
        fontsize=18)
  axes = [Axis(figure[1, index];
               title="($(Char('a' + index - 1))) $(mode_title(mode))",
               xlabel="θ / π", ylabel="−d²⟨ZZ⟩/dx² (finite difference)",
               xgridvisible=false, ygridvisible=false)
          for (index, mode) in enumerate(options.noise_modes)]

  for (index, (axis, mode)) in enumerate(zip(axes, options.noise_modes))
    vlines!(axis, [CRITICAL_X]; color=(:gray, 0.6), linestyle=:dash, linewidth=1.5)
    for (color_index, L) in enumerate(options.system_sizes)
      record = records[(mode, L)]
      if record.nseeds > 1
        band!(axis, record.x, record.curvature .- record.sem,
              record.curvature .+ record.sem;
              color=(colors[color_index], 0.16))
      end
      lines!(axis, record.x, record.curvature; color=colors[color_index],
             linewidth=2.4, label="L = $L")
    end
    xlims!(axis, first(reference_grid), last(reference_grid))
    ylims!(axis, ylower, yupper)
    Legend(figure[2, index], axis; orientation=:horizontal, nbanks=4,
           framevisible=false, labelsize=11)
  end
  linkxaxes!(axes...)
  linkyaxes!(axes...)

  local_files = output_pair(options.output)
  critical_files = output_pair(splitext(options.output)[1] * "_at_critical.png")
  mkpath(dirname(options.output))
  save(local_files.png, figure)
  save(local_files.pdf, figure)

  summary = Figure(size=(740, 510), fontsize=17)
  axis = Axis(summary[1, 1]; xlabel="System size L",
              ylabel="−d²⟨ZZ⟩/dx² at θ/π = −0.25",
              title="Centered finite difference at the critical angle",
              xgridvisible=false, ygridvisible=false)
  for (mode, color, marker) in zip(options.noise_modes,
                                   ("#0072B2", "#D55E00"), (:circle, :rect))
    values = [records[(mode, L)].center for L in options.system_sizes]
    errors = [records[(mode, L)].center_sem for L in options.system_sizes]
    errorbars!(axis, options.system_sizes, values, errors;
               color, whiskerwidth=9)
    scatterlines!(axis, options.system_sizes, values; color, marker,
                  markersize=12, linewidth=2.5, label=mode_title(mode))
  end
  axislegend(axis; position=:lt, framevisible=false, labelsize=12)
  save(critical_files.png, summary)
  save(critical_files.pdf, summary)

  for path in (local_files.png, local_files.pdf, critical_files.png, critical_files.pdf)
    println("Saved plot: $path")
  end
  return (; local_files, critical_files)
end

if abspath(PROGRAM_FILE) == @__FILE__
  plot_curvature(curvature_options(ARGS))
end
