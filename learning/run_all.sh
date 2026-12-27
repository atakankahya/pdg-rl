# Main results of learning/README.md (cloning, PPO, PPO from scratch). Takes about 4 hours on a laptop.
# Two queues run side by side; the final test runs alone, because it also measures time.
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python
LOG=../out/learning/logs
mkdir -p $LOG
$PY check_env.py > $LOG/check_env.log 2>&1

(
    set -e
    for s in 0 1 2; do
        $PY imitate.py $s 4 300 0.15 bc > $LOG/bc-$s.log 2>&1
        $PY ppo.py bc-$s/best.pt $s 150 ppo > $LOG/ppo-$s.log 2>&1
    done
    $PY imitate.py 0 4 300 0.0 bcm0 > $LOG/bcm0-0.log 2>&1
    $PY ppo.py bcm0-0/best.pt 0 150 ppom0 > $LOG/ppom0-0.log 2>&1
) &
teacher=$!
for s in 0 1 2; do $PY ppo.py scratch $s 500 scratch > $LOG/scratch-$s.log 2>&1; done
wait $teacher

$PY evaluate.py 1000 > $LOG/evaluate.log 2>&1
