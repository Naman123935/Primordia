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

## Second experiment · can agents forage using pixels alone?

The visual branch replaces the direction input with an agent-centered, north-up 7×7 RGB raster. The palette distinguishes berries, decorative stones, other bodies, floor and walls. Each cell is one pixel. Food hides decorative stones. No semantic channels, distance, nearest-target computation, energy, legal-action mask or agent ID enter the network. Food color is fixed. This measures learning a color and movement association in a small grid, not general object recognition.

From the same environment:

    . .\env.ps1
    $env:OPENBLAS_NUM_THREADS='1'
    & $py -m unittest -v
    foreach ($s in 11,23,37,53,71) { & $py vision.py --seed $s }
    & $py vision.py --verify 11

Each new seed writes runs/vision-SEED once. Keep existing runs. Use --verify SEED to recheck without retraining. The trace stores pixel hashes, world states, decoration positions, actions, probabilities and effects. Verification renders observations again and reruns the saved weights. It ends at tick 128 or when the last agent dies.

The network shares a learned 1×1 convolution across all cells, then uses a spatial linear layer. REINFORCE with Adam and an entropy bonus trains from consumption alone. Training samples 300 episodes of 40 ticks with eight agents from maps 0–799. Each seed gets 96,000 agent decisions. Validation uses greedy actions on maps 800–819 and counts team pickups over at most 128 ticks. Blind replaces all pixels with floor. Shuffle permutes spatial locations independently per observation. Untrained uses initial weights. All conditions start on matched maps but trajectories diverge.

| Training seed | Vision | Blind | Shuffle | Untrained | Replay ticks on map 820 |
|---|---:|---:|---:|---:|---:|
| 11 | 174.55 | 4.65 | 15.50 | 0.40 | 128 |
| 23 | 116.10 | 4.65 | 15.55 | 1.20 | 59 |
| 37 | 18.40 | 4.65 | 8.35 | 5.20 | 61 |
| 53 | 88.25 | 4.65 | 16.45 | 2.55 | 128 |
| 71 | 141.15 | 2.85 | 22.85 | 3.25 | 128 |
| Mean | 107.69 | 4.29 | 15.74 | 2.52 | |

All five trained models scored higher with intact images. The original uniform random baseline averaged 20 pickups and seed 37 fell below that. The two short replays represent team extinction. Check metrics.json for individual maps. This is exploratory validation, with final maps 900–999 still reserved.

## Live lab · watch the agents

On Windows double-click Launch.cmd after environment setup. The first run creates a seed-11 model if absent and builds Primordia.html. Double-click the HTML directly for offline use. Regenerate after editing or retraining with python export_lab.py. The generated file contains model weights and stays local. The browser runs new neural decisions every tick. The blue training plot is a fixed archive of the earlier run.

Pause and step, click an agent or its number, and compare Vision, Blind, Random and Vision + memory on the same starting map. Switching modes resets that map. Each episode ends at extinction or 128 ticks. The next map then starts. The browser version uses the Python start states with its own deterministic generator for tie-breaking and food respawn. It is a live demo, not a benchmark replay. Demo events are transient. For the Python implementation use python lab.py --open on 127.0.0.1:8765. This separate optional server advances while polled. Ctrl+C stops it.

The memory variant is an explicit eight-position exploration heuristic, not a recurrent network. On revisiting a cell it prioritizes less visited neighbors and cycles through alternatives when stuck. The inspector shows original policy probabilities and highlights the action actually selected. Run python memory.py after training all five seeds for paired Python benchmarks on the same 20 validation maps each. Mean pickups increased from 107.69 to 167.78 and mean survivors from 2.90 to 6.00 of eight. Seed 37 still failed to survive. This is validation data, with no new neural training.

### Dashboard startup checks
Open Primordia.html for the offline simulation. Opening dashboard.html directly now forwards to its sibling Primordia.html. Keep both together. Launch.cmd rebuilds the standalone file from saved weights when the Python environment exists. After an update close older tabs and reopen. A fresh checkout needs the environment and seed-11 run described above.

Optional Node UI regression test after exporting:
    npm.cmd install --prefix .cache/uitest jsdom@29.1.1 @napi-rs/canvas@1.2.1
    node test_ui.cjs

This runs the local-page startup path with intercepted navigation and tests the generated document with a DOM and raster canvas. It checks that the grid changes and that controls and policy switching work.

## Train live from scratch

On Windows, double-click **Train.cmd** after the NumPy environment setup. Leave the terminal open. The separate browser page starts paused. Click **Train**, or **Step** for one tick. The served page only advances while polled. The offline Launch.cmd demonstration still uses frozen weights. Use one training window per seed.

* Eight agents sample decisions from one randomly initialized visual policy. At 40 ticks the team has made 320 decisions. Each agent's food pickups provide its own reward. A single REINFORCE/Adam update changes their shared weights. This short task ends before agents can die early. This is the CPU pilot, not the planned PPO implementation.
* The training panel shows completed updates, pickups per 40-tick round and the trailing 20-round average. The inspector shows sampled actions and the L2 change in the parameters. These scores cannot be compared directly with the 128-tick greedy validation results.
* Repeat round discards only unfinished progress. Stop with Ctrl+C in the launcher window after a save. Run Train.cmd again to resume at the next round. The 300-round cap stops the pilot. For a fresh independent run use a different seed.
* Checkpoints in runs/training-SEED contain model arrays, Adam moments, random state, score history and a compressed decision trace. No checkpoint is sent to GitHub. The writer refuses to replace earlier rounds. A failed save stops the session. Keep all numbered files together. Replay requires the same numerical environment.

PowerShell commands after running . .\env.ps1:

    & $py training.py --doctor
    & $py training.py --seed 23 --open
    & $py training.py --seed 317 --rounds 32
    & $py training.py --seed 317 --verify

The rounds argument adds rounds to an existing run. Verification recomputes every decision and update from initialization without modifying checkpoints. The optional Node UI test uses the dashboard regression dependencies above. Run node test_training_ui.cjs for an HTTP integration test on an isolated temporary run.

## Memory lab · delayed cue

Double-click Memory.cmd on Windows after environment setup. Or run python cue_view.py and open runs/cue-v1/MemoryLab.html. The first launch trains five small NumPy GRUs locally. Later launches reuse the results. The page is a recorded activation viewer, not ongoing training. Use the slider, switch sides and compare both decision panels. Set the delay to 32 for the longest unseen interval. The displayed percentage is a policy probability, not a calibrated confidence estimate.

One lamp flashes, then blank frames, then a decision light. A shared 12-unit GRU reads three binary sensors. No actions are possible until the one left/right choice. The only reward is 1 for matching the flash. Each seed trains for 200 REINFORCE updates of 64 trials with Adam. Training delays are 1, 2, 4 and 8. Test delays also include 16 and 32. Both sides present the exact same final input. Memory is zeroed before processing the decision light in the control. The reverse-cue control evaluates the opposite flash against the original goal.

Results across five training seeds, six delays and two cue sides (60 distinct conditions): 60/60 greedy intact, 30/60 erased, 0/60 reversed. Random choices averaged 50% in the repeated sampling trials. Repeating each side 100 times estimates stochastic choice rates and adds no new stimulus conditions. The seed-11 forage model picked the same side for both identical final RGB views (50%). It is a separate reactive sanity check, not a matched trained baseline. This experiment shows retention of one bit under a forced delay. It does not test navigation, long-term recall or integration into foraging.

Reproduce from scratch without replacing the pilot with python cue_view.py cue-v2. Run python -m unittest -q and node test_cue_ui.cjs (requires jsdom from the dashboard test instructions). Model files, activation exports and results stay in runs/.

## Recurrent foraging · live comparison

Double-click Launch.cmd or use python export_lab.py after generating the seed-11 visual model. Start with Adaptive memory. Pause, select an agent and switch between Vision, Collision, Cleared, GRU and Adaptive. The offline viewer runs five independent worlds together. Switching among them preserves the current round. They share starting locations and initial random seeds, then food respawns and trajectories may differ. Extinct worlds wait for the surviving worlds to finish. The optional Python server runs one selected policy at a time, restarting on switches. Train.cmd still trains only the visual controller.

Each organism keeps a separate 16-unit hidden state, initialized to zero at birth. The recurrent network is trained from scratch on 400 batches of 96 synthetic 20-step random walks including reversals and stalls. It predicts whether moving to each of five destinations would return to one of the previous eight positions. Targets come from the path itself. No absolute coordinates, map, food or other agents enter the GRU. This reuses the memory architecture, not the unrelated lamp task weights. The first action uses only vision. In fixed GRU mode we then multiply visual probabilities by exp(-4 × predicted risk), penalize the last blocked direction by a further exp(-12), normalize and select the highest adjusted probability. Those penalties are design choices. The weights do not change during the demo. The earlier heuristic is still selectable separately.

Reproduce with python revisit.py after generating all five visual models. Results in runs/revisit-validation.json contain per-map pickups, survivors, revisits and decisions. The same GRU is used across five vision seeds on 20 maps each. Rates below pool decisions. This is exploratory validation on maps used during development, not an independent final test.

| Policy | Pickups | Survivors of 8 | Revisits |
|---|---:|---:|---:|
| Vision |107.69|2.90|64.3%|
| Collision rule only |165.74|5.49|50.2%|
| Clear recurrent state before each move input |189.07|5.99|37.2%|
| Full recurrent state |169.88|5.84|32.9%|

The erased condition keeps the latest displacement. Longer memory reduced revisits but collected less food than that control. Collision handling explains much of the gain over vision. Early GRU trials without the collision rule often stalled. The dashboard uses seed 11 with its own browser random stream, not these pooled scores.

## Adaptive memory experiment

Launch.cmd opens Adaptive memory by default. Pause after one step and select an organism. History and Last move show multipliers on two revisit penalties. History uses the full movement GRU. Last move runs the same GRU from zero on the latest displacement. A low multiplier makes a return easier. The displayed risk percentages describe the full-history prediction only.

The gate sees only the highest visual action probability p. Two sigmoid units compute multipliers between 0 and 2 from 4(p - 0.5). The combined penalty is four times the weighted sum of both predicted risks. The collision rule remains separate. High confidence learned to reduce the full-history penalty while increasing the last-move penalty. The gate has no direct food input and cannot identify where food respawned. Weights stay fixed in the viewer.

With visual checkpoints for seeds 11, 23, 37, 53 and 71, run python train_gate.py to reproduce the search. Each of 8 generations scores 16 candidates on the same five paired model/map combinations (map 2000 + 10 times generation + model index). The four highest team pickup totals set the next sampling mean and spread. The final mean is saved in runs/gate-search.json and printed. The shipped copy lives in revisit.deployed_gate(). Retraining leaves the shipped parameters unchanged.

Run python train_gate.py --evaluate to evaluate the shipped weights on maps 3000 through 3019. Each model gets every map, eight creatures and 128 ticks. Raw rows in runs/gate-test.json contain team pickups, survivors, repeats and decisions. Models share the same movement GRU. Rates pool decisions.

| Condition | Mean pickups | Revisit rate |
|---|---:|---:|
| Fixed GRU | 164.17 | 33.66% |
| Cleared each tick | 186.45 | 36.94% |
| Gate with confidence slopes zeroed | 182.28 | 40.44% |
| Gate with history suppressed | 181.70 | 37.55% |
| Adaptive | 181.30 | 36.97% |

Adaptive beat fixed GRU in 61 pairs and tied 9. It beat Cleared in 38 and tied 19. These results do not establish a benefit from confidence conditioning or longer history. Model 37 performed poorly across conditions (about 17 pickups). All models are included.

After python export_lab.py, run node benchmark_live.cjs for the 80 dashboard maps using visual seed 11 and the JS random stream. Mean pickups were 160.275 for Vision, 209.2375 for Collision, 236.875 for Cleared, 199.975 for fixed GRU and 236.35 for Adaptive.
