#!/bin/bash
# ============================================================
# Run optimised_softmoe_atari.py 3 times with random seeds
# Each run:
#   • picks its own random seed (handled inside the Python file)
#   • logs stdout/stderr to logs/softmoe_run<i>.log
#   • runs in parallel, and waits for all jobs to finish
# ============================================================

# Create a logs directory if not already present
mkdir -p logs

# Number of runs
NUM_RUNS=3

echo "🚀 Launching $NUM_RUNS Soft-MoE runs with random seeds..."
echo "Logs will be stored in ./logs/softmoe_run<i>.log"

# # Loop to start runs
# for ((i=1; i<=NUM_RUNS; i++)); do
#   echo "➡️  Starting run $i ..."
#   python3 optimised_softmoe_atari.py > logs/softmoe_run${i}.log 2>&1 &
# done

# # Wait for all background jobs to finish
# wait
# echo "✅ All runs completed successfully!"

# Loop to start runs one by one
for ((i=1; i<=NUM_RUNS; i++)); do
  echo ""
  echo "============================================================"
  echo "➡️  Starting run $i (random seed will be chosen automatically)"
  echo "============================================================"
  # run the Python script and show live output
  python3 optimised_softmoe_atari.py | tee logs/softmoe_run${i}.log
  echo ""
  echo "✅ Run $i finished. Log saved to logs/softmoe_run${i}.log"
done

echo "🎉 All $NUM_RUNS runs completed successfully!"
