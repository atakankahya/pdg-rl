# The air experiment: cloning, DAgger and PPO in air, three seeds.
set -e
cd "$(dirname "$0")"
for s in 0 1 2; do .venv/bin/python train_air.py $s 5 > ../out/learning/logs/air-$s.log 2>&1; done
