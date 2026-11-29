#!/bin/bash
# Overnight COIN++ experiments. Run from the project root:
#     caffeinate -i ./run_overnight.sh
# caffeinate -i keeps the Mac awake while the script runs (keep it plugged in).
# Each experiment writes its own log in logs/, so you can check progress with:
#     tail -f logs/<name>.log
# If one experiment fails, the script still continues with the next one.

cd "$(dirname "$0")"                 # always run from the project folder
source .venv/bin/activate            # use the project's Python environment
mkdir -p logs
export PYTHONUNBUFFERED=1            # write log lines immediately (otherwise Python buffers them)
START=$(date +%s)

run() {
    # $1 = log name, the rest = arguments for step4_coinpp.py
    local name=$1; shift
    echo "=== $(date '+%H:%M') starting $name"
    python step4_coinpp.py --device cpu "$@" > "logs/$name.log" 2>&1
    echo "=== $(date '+%H:%M') finished $name (exit code $?)"
}

# 0) Keep a copy of tonight's 3,000-step d128 results for comparison
if [ -d results/step4_coinpp/d128 ] && [ ! -d results/step4_coinpp/d128_3000steps ]; then
    cp -r results/step4_coinpp/d128 results/step4_coinpp/d128_3000steps
fi

# 1) Longer training: continue d128 from step 3,000 to 15,000
run d128_15k   --latent-dim 128 --steps 15000 --resume

# 2) More fitting steps at compression time (evaluation only, uses the model from 1)
run d128_test10 --latent-dim 128 --phase eval --test-steps 10

# 3) Bigger latents -> higher rates
run d256_15k   --latent-dim 256 --steps 15000
run d512_15k   --latent-dim 512 --steps 15000

END=$(date +%s)
echo "=== All done. Total time: $(( (END - START) / 60 )) min"
