# Thrust-margin experiment. Run after run_all.sh, which already trained 15% (3 seeds) and 0% (seed 0).
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python
LOG=../out/learning/logs
imitate() { $PY imitate.py $1 4 300 $2 $3 > $LOG/$3-$1.log 2>&1; }

(
    set -e
    for s in 1 2; do
        imitate $s 0.0 bcm0
        $PY ppo.py bcm0-$s/best.pt $s 150 ppom0 > $LOG/ppom0-$s.log 2>&1
    done
    for s in 0 1 2; do imitate $s 0.05 bcm5; done
) &
first=$!
for s in 0 1 2; do imitate $s 0.10 bcm10; imitate $s 0.20 bcm20; done
wait $first
$PY margin_sweep.py 1000 > $LOG/margin_sweep.log 2>&1
