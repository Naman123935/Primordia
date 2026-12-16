# Status · first vertical slice
Run the README checks first. The environment, source, weights and logs live under D:\Primordia. The local Git repository and private GitHub repository were initialized separately due to unavailable Git authentication. Before the first native push fetch origin and reconcile through a branch, compare trees, and preserve both histories. Never force-push.

Completed a small CPU experiment, not the full PLAN.md milestones. Python 3.12, NumPy 2.5.1. Run forage-11, replay 820, 307 food over 128 ticks, 8 survivors. Tests cover priority, occupancy, visibility, repeatability, corruption, truncation and learning.

Next: split world, policies and recorder into modules while retaining the replay fixture. Add versioned configuration, action probability logging, model hashes, resource doctor, quota and paired training seed analysis. Then benchmark torch CPU vs CUDA. No GPU dependency yet. Tracker.csv remains the original planning baseline.

## Visual pilot
Run the second README experiment. Five CPU training seeds, all five traces reverified. Seeds 23 and 37 lost all agents on replay map 820. Retain failed runs. Next investigate greedy loops and stalled agents using repeated position/action counts. Compare exploration strategies on validation maps only. No change to the original baseline.

## Live lab
Offline dashboard export and optional Python service. Regenerate Primordia.html with export_lab.py from the seed-11 model. Python tests, memory.py benchmarks and standalone JS numeric checks completed. Browser rendering requires local visual inspection. Check seed 37 failures and compare the heuristic to a learned memory approach next. No background training service.
