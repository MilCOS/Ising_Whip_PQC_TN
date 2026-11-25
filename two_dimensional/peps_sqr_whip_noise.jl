using ITensors
using ITensorMPS
using JLD2
using Printf
using Random
using Statistics

# contract_twopeps_bdr_mps currently reads this value as a global.
global min_chi = 4

include(joinpath(@__DIR__, "peps_funcs.jl"))

const Coord = Tuple{Int,Int}
const DirectedEdge = Tuple{Coord,Coord}

function theta_grid_pi(theta_min, theta_max, ntheta, critical_window, critical_step)
  theta_min <= theta_max || error("theta-min-pi must not exceed theta-max-pi")
  ntheta >= 1 || error("ntheta must be at least 1")
  critical_window >= 0 || error("critical-window-pi must be nonnegative")
  critical_step >= 0 || error("critical-step-pi must be nonnegative")

  grid = ntheta == 1 ? [Float64(theta_min)] :
         collect(range(Float64(theta_min), Float64(theta_max); length=ntheta))
  if critical_window > 0 && critical_step > 0
    for critical_point in (-0.25, 0.25)
      theta_min <= critical_point <= theta_max || continue
      lower = max(theta_min, critical_point - critical_window)
      upper = min(theta_max, critical_point + critical_window)
      append!(grid, lower:critical_step:upper)
      # Explicitly retain the window ends and the transition point even when
      # floating-point range construction does not land exactly on them.
      append!(grid, (lower, critical_point, upper))
    end
  end
  return sort!(unique(round.(grid; digits=14)))
end

Base.@kwdef struct NoiseConfig
  L::Int = 4
  chi::Int = 32
  min_chi::Int = 4
  cutoff::Float64 = 1e-12
  thetas::Vector{Float64} = pi .* theta_grid_pi(0.0, 1.0, 41, 0.05, 0.0025)
  critical_window_pi::Float64 = 0.05
  critical_step_pi::Float64 = 0.0025
  noise_channel::Symbol = :rzy
  sigmas::Vector{Float64} = pi .* [0.0, 0.01, 0.025, 0.05]
  nrealizations::Int = 20
  selector::Symbol = :single
  selected_edges::Vector{DirectedEdge} = DirectedEdge[]
  correlation::Symbol = :independent
  distribution::Symbol = :gaussian
  edge_operators::Vector{String} = ["X"]
  seed::Int = 1234
  output_dir::String = joinpath(@__DIR__, "data", "noise")
end

function usage()
  println("""
Usage:
  julia --project=. two_dimensional/peps_sqr_whip_noise.jl [options]

Options are passed as --name=value:
  --L=4                         lattice side length
  --chi=32                      PEPS/boundary-MPS maximum bond dimension
  --min-chi=4                   boundary-MPS minimum bond dimension
  --cutoff=1e-12                tensor truncation cutoff
  --theta-min-pi=0              minimum theta divided by pi
  --theta-max-pi=1.0            maximum theta divided by pi
  --ntheta=41                   number of theta points
  --critical-window-pi=0.05     half-width refined around theta/pi=+/-0.25
  --critical-step-pi=0.0025     refined-grid spacing; set 0 to disable
  --rzy-sigmas-pi=0,0.01,0.025,0.05
                                scan additive RZY angle-noise strengths / pi
  --ry-sigmas-pi=0,0.01,0.025,0.05
                                scan local RY error-angle strengths / pi
  --samples=20                  number of disorder realizations
  --selector=single             single, explicit, or all
  --gates="4,3>4,4"             directed coordinate pairs separated by ';'
  --correlation=independent     independent or global noise on selected gates
  --distribution=gaussian       gaussian or uniform (both have unit variance)
  --edge-ops=X                  comma-separated local operators, e.g. X,Z
  --seed=1234                   random seed
  --output=PATH                 output directory

For selector=single, the default gate is (L,L-1)>(L,L). For selector=explicit,
--gates is required. Set either --rzy-sigmas-pi or --ry-sigmas-pi, but not both.
If neither is set, the RZY scan shown above is used. For an RZY scan, additive
noise is alpha_g -> alpha_g + sigma*xi. For an RY scan, an RY(sigma*eta) error
is applied after every selected RZY(i,j), only to site j on which Y acts. The
same standard-noise realization is reused for every theta and every sigma.
""")
end

function parse_edge(text::AbstractString)::DirectedEdge
  endpoints = split(strip(text), ">")
  length(endpoints) == 2 || error("Invalid directed edge '$text'; use x1,y1>x2,y2")
  parse_coord(value) = begin
    xy = parse.(Int, split(strip(value), ","))
    length(xy) == 2 || error("Invalid coordinate '$value'")
    (xy[1], xy[2])
  end
  return (parse_coord(endpoints[1]), parse_coord(endpoints[2]))
end

function parse_edges(text::AbstractString)::Vector{DirectedEdge}
  isempty(strip(text)) && return DirectedEdge[]
  return parse_edge.(split(text, ";"))
end

function parse_options(args)::NoiseConfig
  any(arg -> arg in ("-h", "--help"), args) && (usage(); exit())
  options = Dict{String,String}()
  for arg in args
    startswith(arg, "--") || error("Unknown positional argument '$arg'. Use --help.")
    pair = split(arg[3:end], "="; limit=2)
    length(pair) == 2 || error("Option '$arg' must have the form --name=value")
    options[pair[1]] = pair[2]
  end

  getoption(name, default) = get(options, name, string(default))
  theta_min_pi = parse(Float64, getoption("theta-min-pi", 0.0))
  theta_max_pi = parse(Float64, getoption("theta-max-pi", 1.0))
  ntheta = parse(Int, getoption("ntheta", 41))
  critical_window_pi = parse(Float64, getoption("critical-window-pi", 0.05))
  critical_step_pi = parse(Float64, getoption("critical-step-pi", 0.0025))
  legacy_options = filter(name -> haskey(options, name), ("sigmas-pi", "ry-sigma-pi"))
  isempty(legacy_options) ||
    error("Options --sigmas-pi and --ry-sigma-pi were replaced by " *
          "--rzy-sigmas-pi and --ry-sigmas-pi")
  has_rzy_sigmas = haskey(options, "rzy-sigmas-pi")
  has_ry_sigmas = haskey(options, "ry-sigmas-pi")
  has_rzy_sigmas && has_ry_sigmas &&
    error("Set either --rzy-sigmas-pi or --ry-sigmas-pi, not both")
  noise_channel = has_ry_sigmas ? :ry : :rzy
  sigma_option = has_ry_sigmas ? "ry-sigmas-pi" : "rzy-sigmas-pi"
  sigma_text = getoption(sigma_option, "0,0.01,0.025,0.05")
  sigmas = pi .* parse.(Float64, split(sigma_text, ","))
  edge_ops = uppercase.(strip.(split(getoption("edge-ops", "X"), ",")))
  selected_edges = parse_edges(getoption("gates", ""))

  config = NoiseConfig(
    L=parse(Int, getoption("L", 4)),
    chi=parse(Int, getoption("chi", 32)),
    min_chi=parse(Int, getoption("min-chi", 4)),
    cutoff=parse(Float64, getoption("cutoff", 1e-12)),
    thetas=pi .* theta_grid_pi(theta_min_pi, theta_max_pi, ntheta,
                               critical_window_pi, critical_step_pi),
    critical_window_pi=critical_window_pi,
    critical_step_pi=critical_step_pi,
    noise_channel=noise_channel,
    sigmas=sigmas,
    nrealizations=parse(Int, getoption("samples", 20)),
    selector=Symbol(lowercase(getoption("selector", "single"))),
    selected_edges=selected_edges,
    correlation=Symbol(lowercase(getoption("correlation", "independent"))),
    distribution=Symbol(lowercase(getoption("distribution", "gaussian"))),
    edge_operators=edge_ops,
    seed=parse(Int, getoption("seed", 1234)),
    output_dir=abspath(getoption("output", joinpath(@__DIR__, "data", "noise"))),
  )
  validate(config)
  return config
end

function validate(config::NoiseConfig)
  config.L >= 2 || error("L must be at least 2")
  config.chi >= 1 || error("chi must be positive")
  1 <= config.min_chi <= config.chi || error("min_chi must satisfy 1 <= min_chi <= chi")
  config.cutoff >= 0 || error("cutoff must be nonnegative")
  config.critical_window_pi >= 0 || error("critical_window_pi must be nonnegative")
  config.critical_step_pi >= 0 || error("critical_step_pi must be nonnegative")
  isempty(config.thetas) && error("At least one theta is required")
  isempty(config.sigmas) && error("At least one sigma is required")
  any(sigma -> sigma < 0.0, config.sigmas) && error("Noise strengths must be nonnegative")
  config.noise_channel in (:rzy, :ry) || error("noise_channel must be rzy or ry")
  config.nrealizations >= 1 || error("At least one realization is required")
  config.selector in (:single, :explicit, :all) ||
    error("selector must be single, explicit, or all")
  config.correlation in (:independent, :global) ||
    error("correlation must be independent or global")
  config.distribution in (:gaussian, :uniform) ||
    error("distribution must be gaussian or uniform")
  isempty(config.edge_operators) && error("At least one edge operator is required")
  all(op -> op in ("X", "Z"), config.edge_operators) ||
    error("edge-ops currently supports X and Z")
  length(unique(config.edge_operators)) == length(config.edge_operators) ||
    error("edge-ops contains duplicates")
  return nothing
end

function resolved_edges(config::NoiseConfig)::Vector{DirectedEdge}
  if config.selector == :single && isempty(config.selected_edges)
    return [((config.L, config.L - 1), (config.L, config.L))]
  elseif config.selector == :single
    length(config.selected_edges) == 1 || error("single selector requires exactly one gate")
    return config.selected_edges
  elseif config.selector == :explicit
    isempty(config.selected_edges) && error("explicit selector requires --gates")
    return unique(config.selected_edges)
  else
    return DirectedEdge[]
  end
end

function selected_gate_indices(config::NoiseConfig, gates::GateNet)
  config.selector == :all && return collect(1:gates.Ngates)
  wanted_edges = resolved_edges(config)
  wanted_indices = [(coor2idx(edge[1], config.L), coor2idx(edge[2], config.L)) for edge in wanted_edges]
  selected = Int[]
  for edge in wanted_indices
    gate_id = findfirst(==(edge), gates.indices)
    isnothing(gate_id) && error("Directed edge $edge is not a gate in the L=$(config.L) whip circuit")
    push!(selected, gate_id)
  end
  return unique(selected)
end

function lower_boundary_sites(L::Int)
  # The two outgoing sides of the DAG nearest the sink, excluding the sink (L,L).
  coords = vcat([(L, y) for y in 1:(L - 1)], [(x, L) for x in 1:(L - 1)])
  @assert length(coords) == 2L - 2
  return coords, coor2idx.(coords, L)
end

function terminal_zz_sites(L::Int)
  coords = ((L, L - 1), (L, L))
  return coords, (coor2idx(coords[1], L), coor2idx(coords[2], L))
end

function expectation_one_site(psi, sites, site::Int, operator::String, normalization, chi, cutoff)
  observable_psi = deepcopy(psi)
  observable_psi[site] *= op(operator, sites[site])
  noprime!(observable_psi[site], tags="Site")
  value = contract_twopeps_bdr_mps(observable_psi, psi, chi, cutoff; plev=0)
  return real(value / normalization)
end

function expectation_zz(psi, sites, pair::Tuple{Int,Int}, normalization, chi, cutoff)
  observable_psi = deepcopy(psi)
  for site in pair
    observable_psi[site] *= op("Z", sites[site])
    noprime!(observable_psi[site], tags="Site")
  end
  value = contract_twopeps_bdr_mps(observable_psi, psi, chi, cutoff; plev=0)
  return real(value / normalization)
end

function standard_noise(config::NoiseConfig, nselected::Int; seed_offset::Int=0)
  rng = MersenneTwister(config.seed + seed_offset)
  ncolumns = config.correlation == :global ? 1 : nselected
  noise = if config.distribution == :gaussian
    randn(rng, config.nrealizations, ncolumns)
  else
    sqrt(3.0) .* (2.0 .* rand(rng, config.nrealizations, ncolumns) .- 1.0)
  end
  return config.correlation == :global ? repeat(noise, 1, nselected) : noise
end

function standard_ry_noise(config::NoiseConfig, nselected::Int)
  # Use a separate deterministic stream so RZY and RY errors are independent.
  rng = MersenneTwister(config.seed + 104729)
  ncolumns = config.correlation == :global ? 1 : nselected
  noise = config.distribution == :gaussian ?
          randn(rng, config.nrealizations, ncolumns) :
          sqrt(3.0) .* (2.0 .* rand(rng, config.nrealizations, ncolumns) .- 1.0)
  return config.correlation == :global ? repeat(noise, 1, nselected) : noise
end

function apply_ry!(peps, sites, site_id::Int, angle::Real)
  site = sites[site_id]
  cosine = cos(angle / 2)
  sine = sin(angle / 2)
  matrix = [cosine -sine; sine cosine]
  gate = ITensor(matrix, prime(site), site)
  peps[site_id] *= gate
  noprime!(peps[site_id], tags="Site")
  return peps
end

function make_contraction_with_ry_noise!(gates::GateNet, tensors::Array{ITensor}, peps,
                                         sites, chi, cutoff, selected_positions,
                                         ry_angles)
  for gate_id in 1:gates.Ngates
    site_i, site_j = gates.indices[gate_id]
    @assert site_i < site_j
    peps_local_contraction!(peps, tensors[gate_id], site_i, site_j, chi, cutoff)
    position = get(selected_positions, gate_id, 0)
    if position != 0
      # RZY(i,j) means that Z acts on i and Y acts on j. Apply the local
      # RY error only to the latter site.
      apply_ry!(peps, sites, site_j, ry_angles[position])
    end
  end
  return peps
end

function mean_and_sem(samples; realization_dim::Int)
  average = dropdims(mean(samples; dims=realization_dim); dims=realization_dim)
  if size(samples, realization_dim) == 1
    standard_error = zeros(size(average))
  else
    standard_error = dropdims(std(samples; dims=realization_dim); dims=realization_dim) ./
                     sqrt(size(samples, realization_dim))
  end
  return average, standard_error
end

function selector_description(config, selected_edges)
  config.selector == :all && return "all"
  return join(["$(edge[1])>$(edge[2])" for edge in selected_edges], ";")
end

function run_noise_scan(config::NoiseConfig)
  validate(config)
  global min_chi = config.min_chi

  nsites = config.L^2
  initial_peps = twodim_sqr_peps(config.L, "+"^nsites)
  sites = get_siteinds(initial_peps)
  reference_gates = make_sqr_whip_gates_obc(config.L, first(config.thetas))
  selected_ids = selected_gate_indices(config, reference_gates)
  selected_edges = [(idx2coor(reference_gates.indices[id][1], config.L),
                     idx2coor(reference_gates.indices[id][2], config.L)) for id in selected_ids]
  selected_positions = Dict(gate_id => position for (position, gate_id) in enumerate(selected_ids))
  selected_sites = [reference_gates.indices[id] for id in selected_ids]
  selected_ry_sites = [reference_gates.indices[id][2] for id in selected_ids]
  rzy_noise_draws = standard_noise(config, length(selected_ids))
  ry_noise_draws = standard_ry_noise(config, length(selected_ids))
  boundary_coords, boundary_sites = lower_boundary_sites(config.L)
  zz_coords, zz_sites = terminal_zz_sites(config.L)

  nsigma = length(config.sigmas)
  ntheta = length(config.thetas)
  nsamples = config.nrealizations
  noperators = length(config.edge_operators)
  nboundary = length(boundary_sites)
  zz_samples = Array{Float64}(undef, nsigma, ntheta, nsamples)
  edge_local_samples = Array{Float64}(undef, noperators, nsigma, ntheta, nsamples, nboundary)

  total_states = nsigma * ntheta * nsamples
  completed = 0
  start_time = time_ns()
  println("Starting noisy PEPS scan")
  println("  L=$(config.L), chi=$(config.chi), min_chi=$(config.min_chi), cutoff=$(config.cutoff)")
  println("  theta/pi=$(extrema(config.thetas ./ pi)), points=$(length(config.thetas)), " *
          "critical window=$(config.critical_window_pi), step=$(config.critical_step_pi)")
  println("  selector=$(config.selector), gates=$(selector_description(config, selected_edges))")
  println("  noise channel=$(uppercase(String(config.noise_channel))), " *
          "sigma/pi=$(config.sigmas ./ pi)")
  println("  edge operators=$(join(config.edge_operators, ',')), realizations=$(config.nrealizations)")

  for realization in 1:nsamples
    for (sigma_id, sigma) in enumerate(config.sigmas)
      if iszero(sigma) && realization > 1
        zz_samples[sigma_id, :, realization] .= zz_samples[sigma_id, :, 1]
        edge_local_samples[:, sigma_id, :, realization, :] .=
          edge_local_samples[:, sigma_id, :, 1, :]
        completed += ntheta
        @printf("  realization %d/%d, sigma/pi=%g reused clean curve (%d/%d states)\n",
                realization, nsamples, sigma / pi, completed, total_states)
        continue
      end
      for (theta_id, theta) in enumerate(config.thetas)
        psi = deepcopy(initial_peps)
        gates = make_sqr_whip_gates_obc(config.L, theta)
        if config.noise_channel == :rzy
          gates.paras[selected_ids] .+= sigma .* rzy_noise_draws[realization, :]
        end
        zytensors = make_tensormap_of_ZY(gates, sites)
        if config.noise_channel == :rzy || iszero(sigma)
          make_contraction_peps!(gates, zytensors, psi, config.chi, config.cutoff)
        else
          ry_angles = sigma .* view(ry_noise_draws, realization, :)
          make_contraction_with_ry_noise!(gates, zytensors, psi, sites,
                                          config.chi, config.cutoff,
                                          selected_positions, ry_angles)
        end

        normalization = contract_twopeps_bdr_mps(psi, psi, config.chi, config.cutoff; plev=0)
        isfinite(real(normalization)) || error("Non-finite PEPS norm at theta=$theta, sigma=$sigma")
        zz_samples[sigma_id, theta_id, realization] =
          expectation_zz(psi, sites, zz_sites, normalization, config.chi, config.cutoff)

        for operator_id in eachindex(config.edge_operators)
          operator = config.edge_operators[operator_id]
          for boundary_id in eachindex(boundary_sites)
            edge_local_samples[operator_id, sigma_id, theta_id, realization, boundary_id] =
              expectation_one_site(psi, sites, boundary_sites[boundary_id], operator,
                                   normalization, config.chi, config.cutoff)
          end
        end
        completed += 1
      end
      @printf("  realization %d/%d, sigma/pi=%g (%d/%d states)\n",
              realization, nsamples, sigma / pi, completed, total_states)
    end
  end

  edge_samples = dropdims(mean(edge_local_samples; dims=5); dims=5)
  zz_mean, zz_sem = mean_and_sem(zz_samples; realization_dim=3)
  edge_mean, edge_sem = mean_and_sem(edge_samples; realization_dim=4)
  elapsed_seconds = (time_ns() - start_time) * 1e-9

  mkpath(config.output_dir)
  gate_tag = if config.selector == :all
    "all"
  elseif length(selected_ids) <= 4
    "g" * join(selected_ids, "-")
  else
    "g$(first(selected_ids))-$(last(selected_ids))-n$(length(selected_ids))"
  end
  sigma_strings = [replace(@sprintf("%.6g", sigma / pi), "." => "p", "-" => "m")
                   for sigma in config.sigmas]
  sigma_tag = length(sigma_strings) <= 4 ? join(sigma_strings, "-") :
              "$(first(sigma_strings))-$(last(sigma_strings))-n$(length(sigma_strings))"
  channel_tag = "$(config.noise_channel)scan_s$(sigma_tag)pi"
  base_name = "peps_whip_noise_L$(config.L)_chi$(config.chi)_$(config.selector)_" *
              "$(gate_tag)_$(config.correlation)_$(config.distribution)_" *
              "$(channel_tag)_$(join(config.edge_operators, ""))_seed$(config.seed)"
  data_path = joinpath(config.output_dir, base_name * ".jld2")
  selected_noise_draws = config.noise_channel == :rzy ? rzy_noise_draws : ry_noise_draws
  saved_noise_angles = reshape(config.sigmas, :, 1, 1) .*
                       reshape(selected_noise_draws, 1, size(selected_noise_draws)...)
  jldsave(data_path;
    saved_thetas=config.thetas,
    saved_sigmas=config.sigmas,
    saved_noise_channel=String(config.noise_channel),
    saved_rzy_sigmas=config.noise_channel == :rzy ? config.sigmas : Float64[],
    saved_ry_sigmas=config.noise_channel == :ry ? config.sigmas : Float64[],
    saved_zz_samples=zz_samples,
    saved_zz_mean=zz_mean,
    saved_zz_sem=zz_sem,
    saved_edge_operators=config.edge_operators,
    saved_edge_local_samples=edge_local_samples,
    saved_edge_samples=edge_samples,
    saved_edge_mean=edge_mean,
    saved_edge_sem=edge_sem,
    saved_boundary_coords=boundary_coords,
    saved_terminal_zz_coords=zz_coords,
    saved_selected_gate_ids=selected_ids,
    saved_selected_edges=selected_edges,
    saved_selected_sites=selected_sites,
    saved_selected_ry_sites=selected_ry_sites,
    saved_noise_draws=selected_noise_draws,
    saved_noise_angles=saved_noise_angles,
    saved_rzy_noise_draws=rzy_noise_draws,
    saved_ry_noise_draws=ry_noise_draws,
    noise_model=config.noise_channel == :rzy ? "rzy_additive_angle" :
                                               "post_selected_gate_y_site_ry",
    rzy_noise_model="additive_angle",
    ry_noise_model="post_selected_gate_y_site_rotation",
    ry_gate_convention="exp(-i*beta*Y/2)",
    ry_applied_after_each_selected_rzy=true,
    ry_target="second_site_y_factor",
    noise_channel=String(config.noise_channel),
    noise_correlation=String(config.correlation),
    noise_distribution=String(config.distribution),
    selector=String(config.selector),
    L=config.L,
    chi=config.chi,
    min_chi=config.min_chi,
    cutoff=config.cutoff,
    theta_sampling="critical_refined",
    critical_window_pi=config.critical_window_pi,
    critical_step_pi=config.critical_step_pi,
    seed=config.seed,
    nrealizations=config.nrealizations,
    total_time_sec=elapsed_seconds,
  )

  println("Saved data: $data_path")
  @printf("Elapsed time: %.3f seconds\n", elapsed_seconds)
  return (; data_path, zz_mean, zz_sem, edge_mean, edge_sem)
end

if abspath(PROGRAM_FILE) == @__FILE__
  run_noise_scan(parse_options(ARGS))
end
