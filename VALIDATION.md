# Validation

Validation used the `mjlab` conda environment with `mjlab==1.2.0`.

- `python -m unittest discover -s tests -v` passed all ten tests, including the rough recovery costs and the lift timeout on control step 250.
- The original extraction registered `PT2_gait`, `PT2_gait_rough`, and `PT2_stair_v1`.
- Forty source-repository tests for rough terrain and touchdown passed against the standalone package after adapting imports to its configuration layout.
- `PT2_gait_rough` completed two GPU training iterations with 32 environments, saved checkpoints, and exported an ONNX policy that passed the ONNX checker. The simulator reported 296 actor and 891 critic observations.
- The PT2 MJCF loads with MuJoCo and reports 21 actuators. All 36 bundled motion files have finite position, velocity, and body-state arrays with 21 joint columns.
- At extraction, a wheel build included the PT2 MJCF, mesh files, and both motion datasets. All three tasks completed one GPU training iteration with 8 environments and saved a checkpoint and ONNX policy.

After adding `PT2_up`, all eleven package tests passed. A 10-environment run
assigned four environments to delayed recovery and completed two GPU training
iterations. It saved a checkpoint and a policy that passed the ONNX checker.
A separate simulation check verified the fallen reset poses, immediate failure
in ordinary environments, continuation after recovery, reset on the 400th
consecutive fallen step, and episode timeout.
