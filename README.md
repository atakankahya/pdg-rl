# pdg-rl

A neural network that lands a rocket. It reads the 14 states of the vehicle and returns a thrust vector 20
times per second. No optimizer runs during the flight.

The network first copies landings of an optimizer (SCvx with replanning and a PD tracker) and then improves
with PPO. I used this recipe in my MSc thesis to detumble a satellite and wanted to see if it also works on
a rocket.

**Built on [pdg](https://github.com/Krataios14/pdg) by Alexandros Marinopoulos.** The convex solver, the SCvx
planner, the PD tracker and the 6-DoF simulator are from that project. The original README is in
[docs/pdg.md](docs/pdg.md).

## Results

Starts between 400 and 1000 m, with wind, gusts, noisy sensors and engine errors. 1000 rockets that were not
used in training. The network column shows the range over three separate trainings.

| Case | **Network** | SCvx replanning + PD |
|---|---|---|
| Normal engine errors | **97.6-98.5%** | 95.5% |
| Engine errors twice as large | **92.5-96.3%** | 81.8% |
| Strong wind, 10 m/s | **89.5-91.0%** | 85.7% |

One command of the network takes 0.04 ms on a laptop core, one SCvx replan about 430 ms.

The comparison needs some care: the network met wind and engine errors in training, while the planner and the
PD tracker know neither. A better tracker would close part of the gap. Everything here is simulation.

All experiments, the training steps and the limits are in [learning/README.md](learning/README.md).

## Try it

Needs CMake, a C++17 compiler and [uv](https://docs.astral.sh/uv/). The trained networks are in the repository.

```bash
git clone https://github.com/atakankahya/pdg-rl.git
cd pdg-rl/learning
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python torch numpy matplotlib
.venv/bin/python fly_final.py
```

This builds the simulator and lands 1000 rockets with each of the three networks.

## What was added to pdg

- `learning/`: cloning, DAgger, PPO, the tests and the trained networks
- replanning during the flight (`examples/Replanner.hpp`, `examples/MpcController.hpp`)
- IMU, GNSS and radar altimeter with an error-state Kalman filter (`sensors.hpp`, `navigation.hpp`)
- aerodynamics, wind and gusts (`aero.hpp`, `wind.hpp`)

## License

MIT, as the original project.
