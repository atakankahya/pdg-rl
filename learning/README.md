# Learned rocket landing

A neural network lands the 6-DoF rocket from up to 1000 m, in wind and with engine errors. It reads the 14 states and returns a thrust
vector 20 times per second. No optimizer runs during the flight: SCvx + PD is only the teacher.

The method comes from my MSc thesis, where a network learned to detumble a satellite by first copying
a classical controller and then improving with PPO. Both systems are underactuated: magnetorquers give no
torque along the magnetic field, and a rocket with one gimbaled engine has to tilt before it can move
sideways. The question here was whether the same recipe works on a rocket, with an optimizer as the
teacher.

## Training

1. **Cloning** (`imitate.py`). The teacher lands 300 rockets and the network copies it.
2. **DAgger** (`imitate.py`). The network flies, the teacher gives the right command for the states it
   reached, and the network trains on everything so far. Four rounds of 300 flights.
3. **Critic pre-training** (`ppo.py`). The network is frozen while the critic learns. The critic also
   sees the engine errors, but it is not used in flight.
4. **PPO** (`ppo.py`). 150 updates of 1024 landings. The reward is +10 for a good landing, minus the
   miss, minus 0.005 per kg of propellant.

The teacher plans with 15% less thrust than the engine has.

## Results

Every number is 1000 landings that were not used in training, and ranges are three separate trainings.
A landing counts within 5 m of the pad, 4 m/s down, 2 m/s sideways and 7 deg of tilt. 1x engine errors
are 2% thrust, 1% Isp and 0.2 deg misalignment (1 sigma) plus 50 ms of lag. Cloning trained up to 1.5x
and PPO up to 2x.

| Controller | 1x | 2x | 3x | propellant at 1x |
|---|---|---|---|---|
| **Cloning + DAgger + PPO** | 100% | 98.8-99.8% | 91.9-97.6% | 1015-1029 kg |
| Cloning + DAgger | 99.7-100% | 88.1-95.6% | 65.1-75.4% | 991-1006 kg |
| PPO from scratch | 100% | 98.1-99.7% | 87.1-93.9% | 1079-1167 kg |
| SCvx replanning + PD | 99.4% | 87.6% | 70.3% | 1046 kg |

PPO brings most of the robustness. The full pipeline also uses less propellant than PPO from scratch, but the
two trainings differ in reward, exploration and learning rate too, so the saving may not come from cloning
alone. One command takes 0.04 ms on a laptop core, one SCvx replan about 430 ms.

### Sensors, tilt and wind

One difficulty at a time, with 1x engine errors. The state comes from a Kalman filter on simulated IMU,
GNSS and radar altimeter readings.

| Case | Success |
|---|---|
| Sensor errors 1x / 2x / 4x | 100% / 93.5-96.9% / 51.5-55.4% |
| Start tilt up to 30 / 45 deg | 93.8-97.5% / 83.2-88.0% |
| Same, after 150 more PPO updates with tilt | 99.6-100% / 93.1-95.9% |
| Wind 5 / 10 m/s, trained without air | 35.5-51.9% / 28.7-44.3% |
| Wind 5 / 10 m/s, trained in air | 99.5-99.6% / 89.4-92.3% |
| Wind 5 / 10 m/s, SCvx replanning + PD | 98.6% / 89.4% |

### Wide range of starts

The networks above start near 500 m and fail from higher up. So the same training was repeated in wind with
starts between 400 and 1000 m, 45 to 71 m/s of descent, and up to 100 m and 10 m/s of extra sideways position
and speed (`train_height.py`). One training takes about 35 minutes. These are the final networks.

| Case, 1000 new rockets | Trained at 500 m | **Trained on wide starts** | SCvx replanning + PD |
|---|---|---|---|
| Wide starts, engine errors 1x | 17.9-27.6% | **97.6-98.5%** | 95.5% |
| Wide starts, engine errors 2x | 14.1-21.0% | **92.5-96.3%** | 81.8% |
| Wide starts, wind 10 m/s | 15.2-24.4% | **89.5-91.0%** | 85.7% |
| 500 m | 99.1-99.5% | **99.5-100%** | |
| 1000 m | 0-24.6% | **98.8-99.3%** | 97.7% |
| 1500 m, never seen in training | 0% | **93.0-95.3%** | |
| Everything at once: wind 10 m/s, tilt 30 deg, engine and sensors 2x | 9.5-18.2% | **74.2-77.3%** | |

### The teacher needs spare thrust

This was the surprise of the project. A fuel-optimal landing brakes at full thrust, so a network that
copies it has nothing left to correct a small mistake. The training data suffers as well: the teacher flies its
demonstrations with engine errors and disturbed commands, and without spare thrust only about 2% of them land
(about 80% with 5% spare). The two effects are not separated yet. Success at 1x, before PPO:

| Spare thrust | Teacher | Network |
|---|---|---|
| 0% | 31.7% | 0.2-2.2% |
| 5% | 92.0% | 79.3-88.6% |
| 10% | 95.4% | 94.2-98.5% |
| 15% | 97.6% | 98.8-99.6% |
| 20% | 99.4% | 99.8-100% |

Even on a perfect engine, where the teacher without spare thrust lands 99.5%, its copies land none.

## Limits

- Simulation only. The vehicle, its drag and part of the sensor errors are assumed.
- The network handles what it met in training. Trained without air, it fails in air. Trained at 500 m, it
  fails at 1000 m.
- PPO from scratch learns to land too, in about 150 updates. After 500 it still burns 6-13% more propellant.
- The PD baseline is simple and does not estimate the engine errors. A better tracker would close part
  of the gap.
- No fuel slosh, bending or tipping over after touchdown. A real booster also lights its engine at a much higher speed.

## Run

```bash
cd learning
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python torch numpy matplotlib
```

The three final networks are in `networks/`. To fly them on the 1000 test rockets, which takes a few seconds:

```bash
.venv/bin/python fly_final.py
```

To train everything again:

```bash
bash run_all.sh       # main results, about 4 hours on an M5 Pro
bash run_margin.sh    # spare thrust of the teacher
for s in 0 1 2; do .venv/bin/python train_tilt.py $s; done
bash run_air.sh       # training in air and wind
for s in 0 1 2; do .venv/bin/python train_height.py $s; done      # the final networks
.venv/bin/python evaluate_robust.py
.venv/bin/python evaluate_classic.py
.venv/bin/python evaluate_final.py networks
.venv/bin/python evaluate_final.py scvx      # about an hour
.venv/bin/python plot.py
```

`pdg_env.py` is the best place to start reading. `env.cpp` connects it to the C++ simulator, and
`check_env.py` checks that both fly the same landing. Results go to `out/learning/`.
