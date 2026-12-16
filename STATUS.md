# Status · first vertical slice
Run the README checks first. The environment, source, weights and logs live under D:\Primordia. The local Git repository and private GitHub repository were initialized separately due to unavailable Git authentication. Before the first native push fetch origin and reconcile through a branch, compare trees, and preserve both histories. Never force-push.

Completed a small CPU experiment, not the full PLAN.md milestones. Python 3.12, NumPy 2.5.1. Run forage-11, replay 820, 307 food over 128 ticks, 8 survivors. Tests cover priority, occupancy, visibility, repeatability, corruption, truncation and learning.

Next: split world, policies and recorder into modules while retaining the replay fixture. Add versioned configuration, action probability logging, model hashes, resource doctor, quota and paired training seed analysis. Then benchmark torch CPU vs CUDA. No GPU dependency yet. Tracker.csv remains the original planning baseline.
