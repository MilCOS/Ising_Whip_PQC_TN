#!/bin/zsh
set -euo pipefail

SCRIPT_DIR=${0:A:h}
ROOT=${SCRIPT_DIR:h}
OUTPUT_ROOT="$SCRIPT_DIR/data/noise/constant_vs_probability"
SEED=19491

# peps_funcs.jl includes gates.jl relative to the current directory.
cd "$SCRIPT_DIR"
mkdir -p "$OUTPUT_ROOT"
manifest="$OUTPUT_ROOT/gate_selections.tsv"
printf 'mode\tL\tgate_count\tgates\n' > "$manifest"

for L in 10; do
  for mode in fixed10 probability10; do
    if [[ "$mode" == fixed10 ]]; then
      gates=$(julia --project="$ROOT" ./noise_gate_string.jl \
        "$L" count 10 "$((SEED + L))")
    else
      gates=$(julia --project="$ROOT" ./noise_gate_string.jl \
        "$L" probability 0.1 "$((SEED + 1000 + L))")
    fi

    gate_count=$(printf '%s\n' "$gates" | awk -F';' '{print NF}')
    [[ "$gate_count" -gt 0 ]] || { print -u2 "No gates selected for $mode L=$L"; exit 1; }
    if [[ "$mode" == fixed10 && "$gate_count" -ne 10 ]]; then
      print -u2 "Expected 10 gates for L=$L; got $gate_count"
      exit 1
    fi
    printf '%s\t%d\t%d\t%s\n' "$mode" "$L" "$gate_count" "$gates" >> "$manifest"
    print "Running $mode L=$L with $gate_count RZY noise gates"

    julia --project="$ROOT" ./peps_sqr_whip_noise.jl \
      --L="$L" --chi=32 \
      --theta-min-pi=-0.5 --theta-max-pi=0.0 --ntheta=21 \
      --critical-window-pi=0.025 --critical-step-pi=0.005 \
      --rzy-sigmas-pi=0.1 --samples=1 \
      --selector=explicit --gates="$gates" \
      --edge-ops=X --seed="$SEED" \
      --output="$OUTPUT_ROOT/$mode"
  done
done
