# Status · first vertical slice
Run the README checks first. The environment, source, weights and logs live under D:\Primordia. The local Git repository and private GitHub repository were initialized separately due to unavailable Git authentication. Before the first native push fetch origin and reconcile through a branch, compare trees, and preserve both histories. Never force-push.

Completed a small CPU experiment, not the full PLAN.md milestones. Python 3.12, NumPy 2.5.1. Run forage-11, replay 820, 307 food over 128 ticks, 8 survivors. Tests cover priority, occupancy, visibility, repeatability, corruption, truncation and learning.

Next: split world, policies and recorder into modules while retaining the replay fixture. Add versioned configuration, action probability logging, model hashes, resource doctor, quota and paired training seed analysis. Then benchmark torch CPU vs CUDA. No GPU dependency yet. Tracker.csv remains the original planning baseline.

## Visual pilot
Run the second README experiment. Five CPU training seeds, all five traces reverified. Seeds 23 and 37 lost all agents on replay map 820. Retain failed runs. Next investigate greedy loops and stalled agents using repeated position/action counts. Compare exploration strategies on validation maps only. No change to the original baseline.

## Live lab
Offline dashboard export and optional Python service. Regenerate Primordia.html with export_lab.py from the seed-11 model. Python tests, memory.py benchmarks and standalone JS numeric checks completed. Browser rendering requires local visual inspection. Check seed 37 failures and compare the heuristic to a learned memory approach next. No background training service.

## Live training pilot · feature/training-checkpoints
Start Train.cmd for the interactive seed 11 run. Launcher and training.py serve an ephemeral loopback port. Existing frozen Launch.cmd and demo weights unchanged. Doctor snapshot in runs/doctor.json. CPU smoke seed 317 reached 32 rounds (10,240 decisions, 2,475,875 bytes), all replayed. No claim of improvement. 24 Python tests pass. Node DOM and canvas integration against actual HTTP checked step, train, pause and first checkpoint. Test output includes deliberate save failure diagnostics.

This extends the existing REINFORCE pilot. Planned production PPO, GPU support, general recording schema and quotas across all experiment types remain unfinished. Next reconcile the experiment code with the early checklist and run CPU/GPU preflight before scaling. Keep checkpoint version 1 replayable.

## Delayed cue · feature/delayed-cue
Memory.cmd opens the recorded GRU comparison. Generated runs/cue-v1 seed files and results locally. 27 Python tests passed, including finite differences for GRU gradients. DOM test found 60 intact and 30 erased successes. This is an isolated one-bit delay experiment. The foraging network remains feedforward. Next test transfer to a partially observable navigation task with matched inputs, movement costs and a trained reactive control. Preserve replay compatibility.

## Recurrent forage · feature/recurrent-forage
Launch.cmd exports the four-way comparison. Tested 30 Python checks, test_ui.cjs, test_training_ui.cjs and ten-step JS/Python GRU parity. Runs stored under revisit-v1.npz and revisit-validation.json. Revisit prediction uses a new movement-trained GRU. No new visual training. Next test whether a risk penalty learned from rewards can outperform the cleared control without tuning on final maps.
