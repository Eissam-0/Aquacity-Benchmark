#!/usr/bin/env bash
# Full pipeline: three realisations of the city and climate, then the model study
# (full on realisation 0, main comparison only on 1 and 2).
#
# Safe to run again: outputs are never deleted unless you pass --force. A realisation
# is generated only if it has no events yet, and a model run starts only if its
# results are missing.

# treat unset variables as errors
set -u
# work from the folder of this script
cd "$(dirname "$0")"
# optional first argument: --force
FORCE="${1:-}"
echo "=== PIPELINE START $(date) ==="

# folder names for realisation N
data_dir() { [ "$1" = "0" ] && echo data || echo "data_r$1"; }
res_dir()  { [ "$1" = "0" ] && echo results || echo "results_r$1"; }

# stage A for realisations 0, 1 and 2
for R in 0 1 2; do
  D=$(data_dir "$R")
  # number of event files already there
  N=$(ls "$D/events"/*.npz 2>/dev/null | wc -l)
  # build it if forced, or if there are no events yet
  if [ "$FORCE" = "--force" ] || [ "$N" -eq 0 ]; then
    echo "--- STAGE A realisation $R (regenerating; $N events present) ---"
    rm -rf "$D/events"
    python stage_a_generate.py "$R" > "stage_a_r$R.log" 2>&1
    echo "STAGE A r$R exit $?"
    # show the event count and peak depths from the log
    grep -E "REAL EVENTS|peak depth" "stage_a_r$R.log" || true
  else
    echo "--- STAGE A realisation $R: $N events already present, skipping ---"
  fi
done

# stage B for realisations 0, 1 and 2
for R in 0 1 2; do
  E=$(res_dir "$R")
  # skip it if stage_b.json already holds the main table
  if [ "$FORCE" != "--force" ] && python - "$E" <<'PY'
import json,sys,os
p=os.path.join(sys.argv[1],"stage_b.json")
sys.exit(0 if os.path.exists(p) and "main" in json.load(open(p)) else 1)
PY
  then
    echo "--- STAGE B realisation $R: complete results present, skipping ---"
    continue
  fi
  # realisation 0 gets the full run, with the hyperparameter search
  if [ "$R" = "0" ]; then
    echo "--- STAGE B realisation 0 (full study, with hyperparameter search) ---"
    python stage_b_models.py 0 > stage_b_r0.log 2>&1
  else
    echo "--- STAGE B realisation $R (light) ---"
    # the others get the light run
    python stage_b_models.py "$R" --light > "stage_b_r$R.log" 2>&1
  fi
  echo "STAGE B r$R exit $?"
done

echo "=== PIPELINE COMPLETE $(date) ==="
