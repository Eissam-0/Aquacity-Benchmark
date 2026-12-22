#!/usr/bin/env bash
# More realisations, for the replication analysis.
#   bash run_seeds.sh 3 9        generates and runs realisations 3 to 9
#
# Safe to run again, like run_all.sh: a realisation is generated only if it has no
# events yet, and a model run starts only if its results are missing or unfinished
# (stage B writes stage_b.json at checkpoints, so the file alone does not mean the
# run finished). Nothing is deleted.

# treat unset variables as errors
set -u
# work from the folder of this script
cd "$(dirname "$0")"
# first and last realisation, 3 and 9 by default
A="${1:-3}"; B="${2:-9}"
echo "=== SEEDS $A..$B START $(date) ==="

complete() {   # 0 if $1/stage_b.json holds a finished run
  python -c "import json,sys; B=json.load(open(sys.argv[1])); sys.exit(0 if 'main' in B and 'runtime_s' in B else 1)" \
    "$1/stage_b.json" 2>/dev/null
}

# one realisation at a time
for R in $(seq "$A" "$B"); do
  D="data_r$R"; E="results_r$R"
  # event files already there
  N=$(ls "$D/events"/*.npz 2>/dev/null | wc -l)
  # stage A only if there are none
  if [ "$N" -eq 0 ]; then
    echo "--- STAGE A realisation $R ---"
    python stage_a_generate.py "$R" > "stage_a_r$R.log" 2>&1
    echo "STAGE A r$R exit $? ($(ls "$D/events"/*.npz 2>/dev/null | wc -l) events)"
  else
    echo "--- STAGE A r$R: $N events present, skipping ---"
  fi

  # stage B unless a finished run is there
  if ! complete "$E"; then
    echo "--- STAGE B realisation $R (light) ---"
    python stage_b_models.py "$R" --light > "stage_b_r$R.log" 2>&1
    echo "STAGE B r$R exit $?"
  else
    echo "--- STAGE B r$R: results present, skipping ---"
  fi
done

echo "--- extrapolation across every realisation present ---"
# then stage G over every finished realisation
python stage_g_extrapolation.py all >> "stage_g.log" 2>&1
echo "=== SEEDS $A..$B DONE $(date) ==="
