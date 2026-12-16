# Primordia
A local lab for studying what agents learn from their environment. ARGUS records their behavior for reproducible experiments.

See PLAN.md for the research protocol and Tracker.csv for work in progress. Prototype stage. No claims of emergent intelligence.
## First experiment · forage

From this directory with Python 3.12 in PowerShell, run once per fresh checkout:

    . .\env.ps1
    python -m venv .venv
    & $py -m pip install -r requirements.txt

For each session:

    . .\env.ps1
    & $py -m unittest -v
    & $py primordia.py --seed 11
    & $py primordia.py --verify runs/forage-11/trace.jsonl

Use another training seed for a new run. Existing results are never overwritten. Inspect report.json for per-map scores, brain.npz for the weights, and trace.jsonl for initial state, perceptions, action order, collisions, consumption, energy and resulting world states. Verification re-executes logged actions and checks every tick. This checks consistency, not authenticity.

A 7 → 16 → 5 NumPy network learns from 5,000 one-step adjacent-food rewards using REINFORCE. All eight agents share it. Inputs include the nearest visible food vector within three cells and boundary indicators. The agents do not learn vision, cooperation or long-term planning here. Each action consumes energy, entering food restores energy, and food respawns immediately. Contested targets resolve by seeded priority. No following into cells vacated during the same tick.

Validation uses 20 paired maps (800–819), 128 ticks maximum, total pickups per team. Map 820 is a separate replay. Seed 11 averaged 271.90 neural, 270.95 scripted, 20.00 random. One training seed cannot establish superiority over the scripted rule. Results are preliminary. This CPU pilot precedes the larger PPO environment.
