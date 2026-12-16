# PRIMORDIA / ARGUS
## Implementation handbook · revision 1 · 16 December 2026

**Start here after a fresh checkout or a lost chat.** This document specifies a proposed build. No trained agents, measured results, installed project environment or implementation repository are implied. The daily checklist below is authoritative. The companion CSV is a working copy.

**Mission.** Build an offline Windows research sandbox where neural agents move, eat, carry, signal and arrange materials. Test whether training produces useful coordination and shelter without a scripted solution. ARGUS is the independent observer. It records decisions, reconstructs a life, finds behavior changes, answers questions with evidence and writes a report after each experiment. A viewer must be able to select a surprising event, rewind, fork the world and test a competing explanation.

**The five-minute demonstration.** Load a shipped replay on a laptop without internet. Follow two agents carrying a beam. Inspect their visible cells, energy, actions, messages and exact before/after positions. Jump to the first successful transport. Fork immediately before it with messages muted. Compare outcomes over paired seeds. Ask “When did carrying increase?” and open the supporting timeline from the answer. Export the comparison. Use an explicitly labeled scripted fixture if a trained agent has yet to do this. Keep the learned run available even if it failed.

### Time and decision rules

One developer, five 2–3 hour sessions per week. 30 weeks, 150 workdays, 300–450 active hours, including 30 review/recovery days. Day numbers count work sessions. No fixed launch date or unattended overnight runs assumed. Schedule estimates are provisional. Re-estimate after weeks 2, 8 and 16 using measured throughput. Day 150 is a release decision. Unresolved integrity failures delay release. A negative experiment is a valid result.

| Milestone | Day | Exit evidence |
|---|---:|---|
| Reproducible world | 25 | Seeded survival, record, pause, replay and fork pass |
| Learning baseline | 40 | Random, scripted and trained results on unseen maps |
| Interaction lab | 65 | Physical tasks, message intervention and shelter controls run |
| Experimental extensions | 80 | Heat, inheritance and social learning pilots or explicit deferral |
| ARGUS | 105 | Behavioral analysis, queries, evidence links and reports |
| Viewer | 125 | Offline interactive world, brain, history, comparisons and export |
| Research freeze | 140 | Paired trials, limitations, storage and recovery audit |
| Release | 150 | Clean install, offline demo, tagged source and handoff |

**Scope order.** Protect record/replay accuracy, food learning, joint carrying, communication ablation, shelter measurement, simple behavioral analysis, retrieval, a functional viewer and reports. If late, freeze heat, genetics, imitation, neural behavior encoder, optional text generation and visual polish in that order. Preserve an explicit backlog. No claim of language, human-like reasoning or civilization from a reward curve. Continuous robotics, unrestricted construction, learned physics, farming, full human-level cognition and thousands of independent networks are outside this release.

### Local resources and decisions

- Observed Windows host has Python 3.12.5, Node 24.14, Git 2.50.1, RTX 4050 Laptop GPU with 6141 MiB VRAM and driver 581.86. Global torch 2.13.0+cpu reported CUDA unavailable. RAM 16 GB. Last measured free disk about 15.8 GiB C and 28.8 GiB D. Recheck before installation. Do not modify global Python or assume D is writable.
- Start in a new user-owned folder **Primordia**, separate from earlier projects. Prefer D if approved and accessible. Otherwise use a writable local workspace with enough space. Choose the location at setup. Use ASCII short paths for convenience. Do not move personal files or clear caches without approval.
- Targets, to be benchmarked: combined process tree under 5 GiB RAM, GPU allocations under 4 GiB, total project disk 15 GiB including environment, caches, checkpoints, logs and exports. Reserve 5 GiB within that for runs including indexes, videos and reports. Keep 8 GiB free on each used volume. Estimate temporary install peaks separately. Stop before crossing a reserve. If dependencies exceed budget, use CPU and the lightweight viewer first. Ask before raising limits.
- Start 1 world × 8 agents, 24×24 map. Benchmark 1/4/8 worlds with 8 agents and one showcase world with 16/32/64. Increase one dimension at a time. Shared MLP or GRU, individual hidden states. No camera training, LLM training, Rust or dedicated database server required. Never run a large text model beside training. No cloud, paid service, API key, plugin, outside dataset, external asset or specialist skill required. First setup needs ordinary package downloads or a local wheel/npm cache. All experiments, reports and replay stay local.
- Every 10 seconds sample process tree RSS, GPU allocated/reserved and device usage, free disk, write queue depth, world ticks/s, agent steps/s and frame times. Keep browser measurements separate then sum. Reduce parallel worlds, rollout length, hidden size, preview cadence and forensic window before sacrificing recording. Pause on a full writer queue, disk budget or repeated device errors. On laptop power use short monitored runs, manufacturer power settings and unobstructed cooling. Save before sleep. Never change drivers or system power settings automatically.

### Build stack and bootstrap

| Boundary | Choice and job |
|---|---|
| World | Python 3.12, NumPy arrays and integer grid physics. Fixed ticks. PettingZoo Parallel adapter plus Gymnasium spaces for interoperability. No engine required. |
| Learning | PyTorch eager mode, explicit PPO implementation with unit-tested rollout and advantage logic. NumPy baselines, simple evolution and optional GRU. |
| Storage | PyArrow Parquet chunks with Zstandard compression, JSON metadata, NPZ arrays without pickle, SQLite catalog/FTS5, DuckDB read-only analysis of sealed chunks. |
| Analysis | NumPy, scikit-learn clustering and retrieval, SciPy statistics if needed. Rule-based evidence reports first. Optional local sequence model only after baselines. |
| Interface | FastAPI, Pydantic, Uvicorn, localhost REST and WebSocket. React, TypeScript, Vite, Three.js instanced low-poly geometry, SVG charts, CSS. Canvas fallback. |
| Quality | pytest, Hypothesis, Ruff, mypy, Vitest, browser smoke tests via Playwright Chromium if disk allows. Git, Markdown, CSV and print-to-PDF. |
| Packaging | pip-tools lock files per Windows CPU/GPU environment, npm package-lock, PowerShell launcher. No Docker dependency. |

Run these in PowerShell **when implementation begins** in a new empty project directory. These are future instructions, not a claim that files exist. Do not use administrator mode.

~~~powershell
Get-PSDrive -PSProvider FileSystem
python --version
node --version
git --version
nvidia-smi
git init -b main
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
$env:PIP_CACHE_DIR = "$PWD\.cache\pip"
$env:npm_config_cache = "$PWD\.cache\npm"
& $py -m pip install pip-tools
~~~

Create requirements/base.in with numpy, pyarrow, duckdb, pettingzoo, gymnasium, fastapi, uvicorn[standard], pydantic, scikit-learn, psutil, pytest, hypothesis, ruff, mypy. Keep torch in a separate input with its verified wheel source. Start with CPU or select the compatible Windows pip CUDA wheel from [PyTorch Get Started](https://pytorch.org/get-started/locally/) after checking the installed driver. Record the exact working command, wheel versions and hashes. No torchvision or torchaudio required. Compile a combined lock per platform with pip-compile --generate-hashes, record index settings without credentials, install using pip install --require-hashes -r <lock>, then pip check. Keep only one active environment. If no compatible wheel works, document CPU mode. Verify device availability and an actual gradient step before claiming GPU support.

~~~powershell
& $py -c "import torch; print(torch.__version__,torch.cuda.is_available()); d='cuda' if torch.cuda.is_available() else 'cpu'; x=torch.ones(4,device=d,requires_grad=True); x.square().sum().backward(); print(x.grad)"
npm create vite@latest viewer -- --template react-ts
Set-Location viewer
npm install
npm install three
npm install -D @types/three vitest
npm run build
Set-Location ..
~~~

Record the scaffold version. On subsequent installs use npm ci. Pin all tested versions, include the Python package in pyproject.toml, install editable with pip install --no-deps -e . after dependencies. For offline rebuilds prepare a verified wheelhouse and npm cache only if space permits. Distinguish offline runtime from offline installation.

### Repository contract

~~~text
Primordia/
  README.md  PLAN.md  STATUS.md  DECISIONS.md  CHANGELOG.md
  pyproject.toml  requirements/  configs/  schemas/
  src/primordia/
    __main__.py  config.py  seeds.py  resources.py
    world/       state, generation, physics, observation, tasks, adapter
    policies/    random, scripted, shared, recurrent, evolution
    learn/       rollout, ppo, train, eval, checkpoint, curriculum
    record/      events, writer, snapshot, replay, fork, quotas, migrations
    argus/       metrics, windows, changes, clusters, retrieval, evidence, reports
    server/      commands, routes, streams, validation
  viewer/src/    world, timeline, inspector, lineage, lab, reports, api
  tests/         unit, invariants, replay, integration, learning, fixtures, e2e
  scripts/       setup.ps1, doctor.ps1, demo.ps1, verify.ps1, archive.ps1
  docs/          architecture, protocols, data-dictionary, experiments, failure-log
  examples/      tiny approved fixtures and checksummed demo
  runs/          ignored local outputs
~~~

**Process and trust boundaries**

~~~text
config + seed ledger -> coordinator -> world workers <-> batched policy / learner
                              |                |
                      command journal     committed tick + model versions
                                               |
                                    bounded queue -> sole writer
                                               |
                                append journal / snapshots / Parquet
                                               |
                              catalog -> ARGUS reader -> report + evidence
                                               |
          browser <- HTTP + WS <- localhost API <- read-only projection
          browser -> validated pause / step / fork -> coordinator at tick boundary
~~~

World owns physical state. Learner owns model updates. Recorder is the only writer to a run. ARGUS cannot mutate agents. Separate analysis files reference immutable run hashes. Training never depends on browser presence or frame rate. Start in process with explicit interfaces. Add spawned Windows workers behind a main guard only after profiling. Pass arrays/IDs through bounded queues, never CUDA contexts between processes. Serve built viewer and API from 127.0.0.1, same origin. Validate origin, session token and typed control messages. No remote binding, arbitrary SQL, shell input or arbitrary file paths. Only trusted local checkpoints, tensor-only loads where possible. No user uploads, telemetry or external publication by default.

### Simulation specification

**World.** Integer x,y grid, cardinal directions, one cell per agent, occupancy layers for terrain, objects, carriers, roof coverage and weather. A 3D viewer draws this discrete model. Carrying is an abstract joint constraint. No claim of continuous rigid-body lifting. Fixed 10 simulation ticks per simulated second. Run headless as fast as budgets allow. Episode limit 512 ticks initially. Unique IDs are never reused within a run. During baseline training no births and no immediate respawn. Add populations in separately versioned scenarios.

**State.** World has map seed, ticks, season, terrain, resource pools, wind/rain, temperature field and independent RNG streams for map, spawning, conflict priority, policy sampling and mutations. Agent has ID, lineage, parents, birth tick, cell, heading, inventory/grip, integer energy, exposure, previous received symbol, alive flag, policy ID and memory pointer. Object has ID, kind, cell, orientation, weight, support anchors, carrier IDs and state. Use immutable IDs for moved, joined and removed objects. Differentiate environment seeds, learner seeds and evaluation maps.

**Starting rules to tune on development maps.** Energy 600 of 1000, maintenance 1/tick, movement +1 cost, carry +2, exposed storm +4, food +100 capped. Place 12 food cells, replenish after 40 ticks using reachable cells. Balance so stationary agents cannot survive the whole training horizon by waiting. Start survival trials at 350 energy or use a longer horizon. Weather schedule fixed per scenario, visible local cues. Config schema rejects invalid values. Log every reward component and energy reason.

**Observation and action.** Per-agent egocentric 7×7 visible patch with out-of-bounds mask, terrain, food, load, grip, temperature, rain, other agents and roof, plus normalized energy, heading, own grip, previous action and last local symbol. No privileged map or IDs as decision inputs. Receiver in the signaling task cannot see the target. Encode simultaneous choices as one motor action (wait, four moves, eat, grab, release, push, turn left/right, rotate held piece) and one message (silence or 1–8). Only mask impossible body actions using local information. Deliver messages within radius 4 on the next tick, tie-break by logged priority. No covert target cues from masks. Include wait as a legal fallback.

**One tick in order.** Snapshot pre-state → compute observations → collect all intents with policy version → validate against the same pre-state → resolve contested actions with seeded priorities → apply movement, grips and messages atomically → update exposure, food, energy, deaths and births → calculate reward terms, termination/truncation and hashes → commit event batch → publish preview. Reject swaps and overlapping footprints initially. Death releases grips, closes memory and ends that agent's trajectory. Timeouts bootstrap a living agent's value, true death never does. No influence from rendering speed or Python dictionary order.

**Task ladder and success definitions**

1. Forage. One agent first, then multiple. Food first-contact consumption must be distinct from standing still. Measure survival, pickups and energy efficiency. Random and nearest-visible-food baselines bound interpretation.
2. Manipulation. One object, one goal zone. Grab adjacent load and move into free cells. Count first placement only. Shuffle starts. Test whether movement persists after removing shaping.
3. Joint lift. Two agents on designated opposite grip cells of a heavy beam. Both must grip and issue the same translation into clear cells. Otherwise no movement. Require a release inside a target area by deadline. Compare with one grip disabled and a scripted solver. Use a sufficiently wide corridor and verify maps solvable.
4. Communication. Observer sees a randomly selected target among symmetric zones, mover can reach it. Prevent movement cues with a barrier and observer-only channel. Compare intact, muted, delayed and shuffled symbols using identical starts and a frozen policy. Probe on new maps. Measure success change, symbol entropy and receiver action changes. A frequent symbol alone proves no meaning.
5. Shelter. First test one light panel and fixed supports, then movable supports with spanning beams. Use occupancy to calculate roof coverage between aligned supports within a fixed span. Rain penalty falls only on covered cells. Validate open, broken and enclosed configurations. Separate naturally sheltered and agent-created cells. A construction event requires new persistent coverage caused by placements, occupancy during rain and lower exposure versus a matched removal fork. Score survival and energy, never a build-house action. Compare fixed roof, no movable parts and weather disabled.
6. Experimental heat. Abstract bounded heat cells, fuel counters, rain cooling, safe range and excess-heat penalty. Test benefiting from an existing source before adding simulated activation via a material-state transition. No real fire physics. Log maintenance separately from independent discovery.
7. Evolution and culture. In a separate condition freeze gradient updates, select parents by predeclared fitness, copy policies with bounded mutation and log genealogies. Compare random selection and no mutation. For imitation, reset student weights and allow a fixed demonstration budget from prior agents. Compare demonstrations, shuffled demonstrations and none. Separate inherited weights, episodic memory and social observations. Only claim cumulative improvement after repeated independent cohorts outperform controls. Define a generation by cohort replacement, never by PPO update count.

### Learning protocol

Start with random legal actions, a stationary baseline and scripted demonstrations as separately labeled policies. Confirm a scripted agent solves each environment. Keep demonstration data out of independent discovery runs. Log any human assistance, reward shaping, curriculum stage or imitation.

- Shared PPO actor and value head, 2×64 hidden layers, flattened normalized local input. Optional convolution or 64-unit GRU only when memory ablations warrant it. Individual GRU state resets at episode boundary or death. Test shared weights vs unique minds explicitly. Keep per-agent alive masks and rollout boundaries. No privileged actor inputs. Add centralized critic as an ablation only.
- Initial hyperparameters: Adam 0.0003, discount 0.99, GAE 0.95, PPO clip 0.2, entropy coefficient 0.01, value coefficient 0.5, gradient norm cap 0.5. Start 128 world ticks per rollout, 4 epochs, minibatch up to 256 valid transitions. Sum motor and symbol log probabilities. Compute advantages backwards with correct boundary masks, normalize only live samples, shuffle feedforward batches, contiguous sequences for recurrent batches. Store hidden state at segment start. Record KL, entropy, clipping, reward terms, value loss and gradient norms. Stop and snapshot on non-finite values.
- Suggested initial reward: +1 once per successful pickup or delivery as appropriate, -1 death, small survival reward 0.001/tick. Shared team success for joint trials. Optional distance potential logged separately and removed for final evaluation. Penalize actual exposure through energy loss. Never reward chat volume, construction labels or repeated release cycles. Test idling, farming, collusion, action spam, episode truncation and reward leakage.
- First smoke 10,000 agent transitions, then a 100,000-transition pilot if storage and time permit. Budget full trials from measurements: seconds = transitions / measured agent steps per second plus evaluation and checkpoint time. Stop on predeclared budget or plateau on validation only. Try one change per failed pilot, save failed runs. If no learning, check script solvability, rewards, gradients, masks and observation leakage before changing algorithms. Simplify the task and label the change.
- Train maps seeds 0–799, validation 800–899, final 900–999. Reserve learner seeds 11, 23, 37, 53, 71. Use 3 independent seeds for pilots if feasible, target 5 training seeds × 20 paired unseen episodes per condition for final claims. Freeze scenario, policy, endpoints and budgets before opening final set. Never tune on it. If compute is insufficient, report exploratory results. Map seeds alone do not substitute for independent training. Average per training seed, show every seed effect and paired differences, bootstrap training seeds for descriptive 95% intervals with small-sample caveat. Do not treat ticks as independent trials.
- Primary outcomes: forage pickups per episode, joint delivery fraction by timeout, intact minus shuffled communication success, and storm exposure per live tick plus survival and agent-created coverage. Report denominators, early deaths, total attempts and failed runs. Practical learning target: ≥15 percentage-point success gain over random on joint trials, directional consistency in at least 4/5 training seeds. Pre-register before running. Failure to hit it changes the conclusion, not the data. Publish a negative outcome honestly.

### ARGUS recording contract

**What “everything” means.** Capture all committed simulation transitions, including failed and idle actions, births, deaths, decision metadata, messages, world events, object ownership, memory writes, policy updates and all human interventions. Log what was available to each agent via the observation function, masks and input hashes. Seeing a cell does not prove attention. Preserve selected full observations and activations only in research windows. A policy distribution or change in activation cannot establish intent. Unrecorded internals must be marked unavailable.

| Stream and key | Minimum fields |
|---|---|
| Manifest / run | schema and app versions, commit and dirty patch hash, config and scenario hashes, dependencies, hardware, recording tier, seeds, parent run/tick, policy provenance, time, flags |
| Tick / world, episode, tick | ordered event range, state checksum, world deltas, priorities, active policy version, weather, timeouts, interventions |
| Decision / tick, agent | observation hash, motor, symbol, chosen log probability, value, reward terms, valid flag, resolution, before/after delta, memory ref, done flags |
| Interaction / sequence ID | type, actor and peer IDs, object, original and resulting state, message delivery, reason, context |
| Agent / permanent ID | parents, birth, death, cause, membership, genetics, policy lineage |
| Model / update | checkpoint hash and location when retained, config, rollout range, loss, entropy, norms, parameter delta summary, stage |
| Snapshot / tick | complete world arrays, entities, counters, pending queues, seed states, coverage, memory, hash and version |
| Finding / ID | metric version, cohort, start/end, denominator, effect, uncertainty, detector version, supporting event IDs, alternative explanations, verification status |
| Artifact / hash | bytes, relative path, retention class, first/last tick, integrity, available features |

Write a run manifest before tick zero. Tick key always includes run, world and episode. Use monotone per-world sequence numbers and an episode boundary record. Columnar typed arrays, dictionaries for repeated categories, integer coordinates and lossless deltas for physical state. Use nullable fields with reason codes. No wall-clock ordering of simultaneous actions. Save both simulation ticks and wall duration.

**Persistence and recovery.** Single append writer with length-framed checksummed journal, bounded queue and explicit commit watermark. On each durable batch flush and sync before acknowledgment. Seal every 4096 ticks or 16 MiB, whichever first. Write Parquet to a temporary file, verify checksum and row counts, rename atomically on same volume, then transact catalog entry and retire journal range. Crash recovery replays complete frames, deduplicates keys, quarantines incomplete tails, reports uncommitted gaps and rebuilds index from manifests. Never silently bridge gaps. Snapshot at episode start, every 128 ticks and before an intervention. Tune interval after profiling.

**Three modes.** Standard includes core events, policy hashes and sufficient physical deltas to replay all retained ticks. Research adds full sampled observation, action distributions, window features and retained rollout checkpoints. Forensic records activations and recurrent state for selected agents for a bounded span, with a preflight cost estimate. Missing old weights prevent exact inference inspection. Never synthesize missing values from a different checkpoint.

**Three forms of time travel.** Replay applies recorded deltas to nearest verified snapshot and checks state hashes. No retraining. Re-simulation feeds saved actions and RNG states into the pinned engine and compares each hash, stopping on first mismatch. A live fork clones snapshot and pending messages, policy weights, memory and RNG at an eligible tick into a new run with one logged change. Restore recurrent state by stepping from a retained compatible checkpoint if validated. Otherwise restrict forks to saved anchors. Training resume additionally needs optimizer, scheduler, normalizers, rollout cursor, Python/NumPy/torch CPU and GPU RNG and worker states. Save resume points at update boundaries. Cross-device bitwise retraining is never promised.

**Space calculation.** At 100 agents × 20 steps/s × 100 bytes, raw actions alone reach 720 MB per wall hour at 1×. Accelerated simulations scale with actual steps. Measure total sealed bytes per agent transition including snapshots, journals and indexes. Before each run estimate bytes at 1.5× observed rate plus checkpoint and temporary overhead. At 70% warn, at 85% reject new forensic sessions, before 95% pause safely with reserved flush space. If an experiment exceeds quota, shorten it, archive a verified copy locally or explicitly select metrics-only training for a separate non-replayable pilot. No automatic historical deletion. Keep a storage ledger with missing ranges, archive checksums and pinned demo runs. Losing the disk loses the only copy unless the user supplies a second local backup destination.

### ARGUS intelligence, retrieval and reports

1. Build read-only views over sealed chunks, with a separate provisional live tail. Derive per-agent distance, energy balance, food, partner counts, joint displacement, delivery, occupancy, exposure, signal rate and survival. Unit-test with hand-calculated traces. Report alive time and opportunity counts to avoid survivor bias. Keep definition IDs and label known scripts.
2. Use 64-tick windows every 16 ticks within a life. Store normalized rates, transition counts, local context and policy ID. Compare against a per-task baseline. Initially flag shifts >3 robust deviations lasting three windows, with a minimum absolute change and floor for zero variance. Mark weather, age, policy and availability changes. Calibrate on synthetic changes and no-change controls, measure false alarms per 1,000 ticks and delay. Boundary uncertainty is at least the window resolution.
3. Fit scaling and clustering on training windows only. Start with KMeans across a small k grid, stability across seeds and nearest replay exemplars. Leave outliers unclassified. Later compare a GRU predicting next action against frequency and n-gram baselines. Split by run and lineage before windowing. Use embeddings only if held-out retrieval or detection improves. Never call a cluster a discovery automatically.
4. Use SQL templates for counts, time ranges and first occurrences. SQLite FTS5 plus local TF-IDF cosine retrieval for narrative notes and summaries, filtered by run, entity, tick and evidence status. Index facts with versioned provenance. No vector service. Start answer generation with deterministic sentence templates, verified computations and timestamp links. For unsupported questions answer “Insufficient recorded evidence” with missing inputs. Optional local LLM or dense encoder requires explicit model license, disk, RAM and offline test before adoption. No arbitrary model-generated SQL. Treat retrieved notes as data only.
5. For every claim include event range, detector version, uncertainty, confounders and a replay link, e.g. /runs/R/worlds/0/episodes/2?t=128&agent=17. Verify evidence existence before displaying. Distinguish observed event, association, hypothesis and replicated intervention. Never infer motives or label pulses as a language from correlation. No generic intelligence score.
6. Generate creator reports after each run, every configurable number of episodes or actual evolutionary cohorts, and on demand. Contents: run card, coverage/gaps, timeline, per-agent changes, lineage, environment, learning curves, successes and failures, unusual patterns, comparison with prior matching conditions, open hypotheses, counterexamples, next experiment, resource use and evidence appendix. Render Markdown, JSON, CSV tables and standalone escaped HTML with print stylesheet for browser PDF. Keep relative references and a machine-readable evidence manifest.
7. Evaluation set: at least 30 hand-verified questions across direct facts, comparisons, ambiguous IDs, unsupported causes and missing data. Require all cited IDs valid, all deterministic counts correct on fixtures and zero unsupported assertions on negative cases. Show retrieval recall@5 and abstentions. Withhold unreliable answers and show the raw filtered table.

### Viewer, API and operating procedures

Build top-down orthographic 3D, stylized original creatures, clear material silhouettes, rain overlay, zoom and keyboard focus. Render interpolated snapshots only. A frame may be dropped, an event may not. Color plus shapes for lineage, readable contrast, reduced motion and keyboard navigation. Label scripted, learned, replay and fork distinctly. Always show tick, world, policy, speed, lag and recording tier.

| Screen | Required interactions and empty states |
|---|---|
| World | Play, pause, step, speed, follow, map overlays, pending command status and disconnect recovery |
| Brain / life | Local perception, action probabilities when captured, reward terms, recent partners, saved neuron activations, lineage, missing-data badge |
| Evolution | Parent tree, cohort metrics, mutations and selection mode. Hide genetics where absent |
| Communication | Symbol matrix, delayed response, shuffled control, confidence and replay anchors |
| Experiments | Fork eligible tick, choose one intervention, compare matched runs, outcomes and uncertainty |
| ARGUS | Live event filter, seek, anomaly cards, query, citations, export, storage and gaps |

API v1: GET /health, /runs, /runs/{id}/manifest, /events, /snapshot, /agents/{agent}, /metrics, /findings, /artifacts under the run prefix as applicable. Require world, episode and tick range on event reads. Paginate by sequence cursor, cap at 1,000 items. POST /runs, /runs/{id}/commands, /forks, /queries, /reports with validated IDs, experiment settings and idempotency keys. Return job ID and committed tick. Use 409 for stale tick, 422 invalid config, 404 absent data and explicit storage-paused state. WebSocket /v1/live/{id} sends sequence-numbered previews up to 10 Hz. On reconnect fetch last committed snapshot then tail. Browser never directly writes a run. Serve static exports offline with no CDN.

**Target commands to implement** (examples, not available before their scheduled tasks). Module CLI uses argparse, typed config, --help, --dry-run for storage planning, machine-readable --json output and nonzero failure codes. Never silently overwrite an existing run.

~~~text
python -m primordia doctor
python -m primordia simulate --config configs/forage.json --policy scripted --seed 11 --ticks 512
python -m primordia train --config configs/forage.json --seed 11 --steps 10000 --device auto
python -m primordia resume --checkpoint <local-id>
python -m primordia evaluate --checkpoint <local-id> --suite validation
python -m primordia replay --run <id> --verify
python -m primordia fork --run <id> --world 0 --episode 0 --tick 128 --change mute
python -m primordia analyze --run <id>
python -m primordia ask --run <id> --question "Which pair first moved a beam?"
python -m primordia report --run <id> --format all
python -m primordia serve --host 127.0.0.1
python -m primordia archive --run <id> --destination <approved-path>
~~~

**Routine verification.** Activate the project interpreter. Run python -m pytest -q, python -m ruff check ., python -m mypy src. In viewer run npm ci after lock changes, npm run build and npx vitest run. Weekly run scripts/verify.ps1 including replay hashes, one short CPU update, budget checks and browser smoke. Before release test on a fresh local installation and with internet unavailable. Keep every seed/config, test log and known limitation. Record median and p95 timings over repeated runs, preserve failing input before fixes. No external CI required.

**Failure playbook.** If replay differs, find first unequal state and inspect event order, seed stream, float conversion and version. If an agent exploits reward, save trace, add regression test and version scenario before retraining. If training slows, profile world, inference, writer and UI separately. If disk fills stop at durable boundary, validate existing logs, obtain archive approval and resume in a child run. If live view breaks, continue logging and reconnect from cursor. If analysis fails, rebuild derived files only. If a dependency update breaks old data, keep the old reader and use a checked copy migration. If two runs differ in several factors, exclude from causal comparison.

**Release gate.** Run at least 100 short seeded invariant tests and 10 saved replay fixtures, check all retained state hashes and replay seeks, verify fork isolation and corruption handling, validate CPU path and recorded GPU status. Demonstrate loaded world, one trained policy, two physical agents, counterfactual trial, ARGUS query with citations, report, restart and offline replay. Target smooth 30 FPS viewer on the demo scene, interactive seek under 2 seconds and 30-minute stable resource run. Publish measured shortfalls. Missing scientific effects are reported separately from software defects. No release with silent data loss, false provenance, hidden scripted results, invalid evidence or corrupt migration. Package locally, no public upload without permission.

### Working method and continuity

Each day spend 10 minutes reading STATUS.md, 90–130 minutes on one deliverable and 20–40 minutes verifying and logging. Long compute is separate, bounded by storage and user availability. Every fifth day includes recovery time. If a gate fails, use that slot then slide subsequent dependent tasks. No pushing ahead on corrupted data. On reduced scope preserve the record of what was dropped.

Copy this checklist into STATUS.md and update it every session:

~~~text
Day / date / commit / branch:
Current milestone and gate:
Completed tasks and artifacts (relative paths):
Exact commands, seed, run ID and result:
Tests passed / failed / unknown:
RAM / GPU / free disk / retained run sizes:
Assumptions changed and decision record:
Open bugs, blocked decisions and deferred work:
Next single task, prerequisite and verification command:
~~~

Keep PLAN.md, STATUS.md, DECISIONS.md, CHANGELOG.md, data schema versions, lock files, tests and small demo manifests under local version control. Record why each architectural decision was made, alternatives, impact and reversal conditions. Exclude virtual environments, caches, full run logs, credentials and large model files. Index those by path and checksum. At handoff, read status, verify working tree, run doctor and last passing smoke test, then pick the first incomplete day whose gate passed. Never treat unverified historic claims as results.

### Primary references for implementers

Consult [PyTorch installation](https://pytorch.org/get-started/locally/) for the wheel, [reproducibility notes](https://docs.pytorch.org/docs/stable/notes/randomness.html) for determinism limits, [PettingZoo parallel API](https://pettingzoo.farama.org/api/parallel/) for simultaneous agents, [DuckDB Parquet](https://duckdb.org/docs/stable/data/parquet/overview) for analysis, [PPO](https://arxiv.org/abs/1707.06347) for optimization and [multi-agent PPO](https://arxiv.org/abs/2103.01955) for cooperative baselines. These are reading material, not runtime dependencies.

## Daily execution checklist

Each line specifies a task and evidence of completion. The CSV adds a status column and room for the proof path. W = week, D = workday.


### W1 · Foundation

- [ ] **D1** Create repository and continuity files — Save scope, limits, license decision pending and initial local commit.
- [ ] **D2** Inventory hardware, disk and permissions — Save baseline doctor output and writable run path.
- [ ] **D3** Isolate Python and test CPU/CUDA — Save passing gradient check, device and exact install commands.
- [ ] **D4** Scaffold packages, viewer and test runner — Clean import, placeholder page and smoke test pass.
- [ ] **D5** Lock environment and restore from scratch — Verify locks and record actual dependency sizes.

### W2 · World kernel

- [ ] **D6** Define config, IDs and schema versions — Reject invalid dimensions and duplicated IDs.
- [ ] **D7** Create seed streams and map generator — Same seed reproduces map and reachable food.
- [ ] **D8** Implement occupancy and simultaneous intents — Contested cell test has one winner.
- [ ] **D9** Add energy, consumption, cooldown and death — Hand-calculated energy trace matches.
- [ ] **D10** Run deterministic random walks — 100 seeds show no overlaps, negative energy or double pickup.

### W3 · Observation and tasks

- [ ] **D11** Encode local patch, masks and headings — Hidden object cannot affect visible inputs.
- [ ] **D12** Implement reset, step and Parallel adapter — API tests pass for live and terminated agents.
- [ ] **D13** Implement stationary, random and greedy policies — Compare all three on identical maps.
- [ ] **D14** Add simulate CLI and scenario fixtures — One command saves an episode summary.
- [ ] **D15** Balance pilot and review — Stationary agent cannot coast, greedy agent can eat.

### W4 · Black box

- [ ] **D16** Version manifest and event schema — One tick joins agent, object, world and model IDs.
- [ ] **D17** Build append journal and commit watermark — Interrupt mid-frame and recover acknowledged ticks.
- [ ] **D18** Implement bounded queue and Parquet sealing — Verify ordering, hash and row counts after rotation.
- [ ] **D19** Add snapshot, catalog and read-only projection — Rebuild catalog from sealed files.
- [ ] **D20** Measure recording cost and enforce quota — Tiny artificial quota pauses without losing a commit.

### W5 · Replay

- [ ] **D21** Restore snapshots and apply deltas — Every physical state hash matches fixture.
- [ ] **D22** Re-simulate saved actions — Report first mismatch after injected error.
- [ ] **D23** Implement seek and agent life lookup — Find first food, death and last decision exactly.
- [ ] **D24** Fork a world at a snapshot — Child changes leave parent and siblings unchanged.
- [ ] **D25** Gate A, integrity review — 10 recorded episodes replay, seek and recover after interruption.

### W6 · Learning foundations

- [ ] **D26** Batch observations and alive masks — One batched action matches single inference.
- [ ] **D27** Implement actor, value and categorical heads — Legal probabilities sum to one, wait always available.
- [ ] **D28** Collect immutable rollouts with policy IDs — No transition crosses reset or policy boundary.
- [ ] **D29** Implement returns and GAE — Toy trajectories match hand calculations including timeout.
- [ ] **D30** Review learning math — Check terminal bootstrap, masked log probabilities and finite gradients.

### W7 · PPO

- [ ] **D31** Implement clipped objective and update — Frozen minibatch yields finite update and logged losses.
- [ ] **D32** Implement checkpoint, resume and memory resets — Next CPU update matches on deterministic fixture.
- [ ] **D33** Add train and evaluate CLI — Small config produces model, logs and read-only evaluation.
- [ ] **D34** Run 10k-step forage smoke — Plot entropy, reward and pickup rate, inspect one failure.
- [ ] **D35** Profile device and writer — Choose CPU or CUDA by total throughput and memory.

### W8 · Baseline experiment

- [ ] **D36** Separate train, validation and test seed ledgers — Automated overlap check passes.
- [ ] **D37** Run 100k pilot if feasible — Save time and disk forecasts for paired trials.
- [ ] **D38** Compare trained policy with three controls — Export paired per-seed table.
- [ ] **D39** Investigate failure or reward exploits — Reproduce one weak case and add a regression fixture.
- [ ] **D40** Gate B, baseline freeze — Preserve reproducible learned run and honest comparison.

### W9 · Manipulation

- [ ] **D41** Add object poses and grab/release — No two owners, death frees held objects.
- [ ] **D42** Implement push, turn and collision checks — Boundaries and blocked rotations reject cleanly.
- [ ] **D43** Make single-object delivery task — Script solves a randomized set of reachable layouts.
- [ ] **D44** Train easy-to-hard curriculum — Record completion and shaping contribution by stage.
- [ ] **D45** Remove shaping for validation — No reward from repeated drops or idle loops.

### W10 · Cooperative lift

- [ ] **D46** Implement two opposing grip slots — Single carrier cannot move heavy load.
- [ ] **D47** Resolve matched translations atomically — No partial move on disagreement or obstacle.
- [ ] **D48** Implement paired delivery fixture — Script succeeds and one-grip control fails.
- [ ] **D49** Run shared team PPO pilot — Save team loss, delivery and near-miss traces.
- [ ] **D50** Test unseen arrangements — Compare random, scripted and learned rates with denominators.

### W11 · Signaling

- [ ] **D51** Add local message queue and delivery events — Tick delay, range and tie-break tests pass.
- [ ] **D52** Build asymmetric observer/mover task — Mover inputs invariant under hidden target changes.
- [ ] **D53** Train communication-enabled pilot — Save joint motor and symbol distributions.
- [ ] **D54** Implement mute, delay and shuffle controls — Only declared channel changes at fork.
- [ ] **D55** Review communication evidence — Record paired effect, entropy and possible side channels.

### W12 · Weather and construction

- [ ] **D56** Implement weather schedule and exposure — Indoor/outdoor energy difference matches rule.
- [ ] **D57** Implement support, panel and coverage layers — Gap, removal and rotation change roof correctly.
- [ ] **D58** Track new coverage and occupied shelter — Exclude preexisting roof and ephemeral placements.
- [ ] **D59** Build scripted shelter and removal fork — Removing panel increases controlled exposure.
- [ ] **D60** Verify construction feasibility — Save map with reachable materials and valid solution.

### W13 · Shelter learning

- [ ] **D61** Stage single-panel curriculum — Save task config and first baseline.
- [ ] **D62** Run survival-based placement pilot — Plot covered ticks, survival and energy.
- [ ] **D63** Test movable supports if pilot allows — Record success or bottleneck without scripted claims.
- [ ] **D64** Evaluate no-weather and fixed-roof controls — Save paired outcome table.
- [ ] **D65** Gate C, physical task review — Confirm valid controls and label negative findings.

### W14 · Thermal pilot

- [ ] **D66** Define bounded temperature state and decay — No runaway or negative fuel in stress trace.
- [ ] **D67** Add existing heat-source task — Script can reach safe range.
- [ ] **D68** Add simulated material-state transition — Replay includes all temperature changes.
- [ ] **D69** Test source removal and maintenance — Separate passive proximity from active maintenance.
- [ ] **D70** Review heat pilot or reallocate — Document observed effect or defer with cost.

### W15 · Evolution pilot

- [ ] **D71** Define cohort schedule, parent ledger and selection — IDs survive across generations without reuse.
- [ ] **D72** Implement bounded mutation and inherited policy hashes — Zero mutation copies exactly.
- [ ] **D73** Add replacement and population caps — No orphaned lineage records.
- [ ] **D74** Compare fitness vs random selection — Export matched cohort table with gradients frozen.
- [ ] **D75** Audit evolution claims — Distinguish cohort, episode, training update and ancestry.

### W16 · Cultural transmission

- [ ] **D76** Record observed demonstrations and permissions — Student input excludes private teacher state.
- [ ] **D77** Train student by behavior cloning — Save held-out action accuracy and task performance.
- [ ] **D78** Compare reset, shuffled and intact demonstrations — Keep observation budget equal.
- [ ] **D79** Test successive cohorts if affordable — Evaluate transfer separately from inherited parameters.
- [ ] **D80** Gate D, scope reset — Freeze optional modules, budget remaining training and document cuts.

### W17 · ARGUS metrics

- [ ] **D81** Implement checked catalog queries — Cross-run IDs never collide.
- [ ] **D82** Build movement, energy and interaction aggregates — Reconcile with manual trace.
- [ ] **D83** Build joint movement, partner and resource metrics — Verify opportunities and denominators.
- [ ] **D84** Add window features, gaps and timeline anchors — No window crosses death or missing data.
- [ ] **D85** Audit statistics — Compare aggregates to raw decisions on three fixtures.

### W18 · Change detection

- [ ] **D86** Create known-change and no-change fixtures — Save ground truth onset intervals.
- [ ] **D87** Implement robust baseline and persistence — Constant features do not trigger division errors.
- [ ] **D88** Add weather, policy and life-stage annotations — Known intervention appears beside flag.
- [ ] **D89** Measure false alarms and delay — Plot thresholds on development traces.
- [ ] **D90** Freeze detector and limitations — Publish sensitivity and unresolved confounders.

### W19 · Pattern discovery

- [ ] **D91** Split traces by run and family — No validation window leaks into training.
- [ ] **D92** Train simple behavior clusters — Save parameters and nearest example replays.
- [ ] **D93** Measure stability across seeds — Mark unstable patterns as tentative.
- [ ] **D94** Pilot sequence encoder if budget permits — Compare against n-gram baseline or defer.
- [ ] **D95** Review exemplar clips — No invented motivations in findings.

### W20 · Evidence retrieval

- [ ] **D96** Create versioned evidence records and links — Every finding resolves to its original run.
- [ ] **D97** Implement structured question templates — Known first event and counts match exact queries.
- [ ] **D98** Build FTS and TF-IDF index — Retrieve a known event from paraphrased questions.
- [ ] **D99** Add answer templates and abstention — Ambiguous IDs and missing traces request clarification.
- [ ] **D100** Benchmark 30 questions — Save citation validity, recall and unsupported claim count.

### W21 · Creator reports

- [ ] **D101** Define report schema and run summary — Coverage and provenance appear before conclusions.
- [ ] **D102** Generate Markdown, CSV and JSON — Totals agree across all formats.
- [ ] **D103** Generate escaped HTML with print CSS — Open offline, print to PDF and check page breaks.
- [ ] **D104** Schedule reports and on-demand reruns — Duplicate trigger produces one report per version.
- [ ] **D105** Gate E, research audit — Reports trace to raw records and flag missing evidence.

### W22 · Local service

- [ ] **D106** Build run manager and lifecycle states — Only one writer controls each run.
- [ ] **D107** Add typed REST routes and cursor paging — Invalid ranges rejected and no duplicates.
- [ ] **D108** Implement pause, step and fork commands — Idempotent commands commit at exact tick.
- [ ] **D109** Stream previews with reconnect — Slow browser cannot stall logging.
- [ ] **D110** Verify local-only access — Reject invalid origins, path traversal and stale controls.

### W23 · World viewer

- [ ] **D111** Create scene, camera, terrain and original geometry — Offline map matches recorded coordinates.
- [ ] **D112** Draw instanced agents, loads and weather — Grip state matches the selected tick.
- [ ] **D113** Implement playback speed, pause and seek — Paused frame and selected tick agree.
- [ ] **D114** Add selection, follow and overlay toggles — Inspect agent after death from history.
- [ ] **D115** Profile viewer and fallback — Save frame statistics and low-detail option.

### W24 · Inspection

- [ ] **D116** Build life timeline and observation panel — Hidden cells remain hidden in agent view.
- [ ] **D117** Add action distribution and memory indicators — Missing capture clearly marked.
- [ ] **D118** Implement bounded neural activation capture — Selected layer shape matches actual model.
- [ ] **D119** Build lineage and cohort views — Navigate to parent or explain unavailable data.
- [ ] **D120** Validate interpretation UI — Scripted fixtures and trained actors visibly distinct.

### W25 · Experiment dashboard

- [ ] **D121** Build message matrix and replay links — Click symbol to inspect sender and receiver.
- [ ] **D122** Build branch wizard with one-change guard — Invalid fork shows missing prerequisite.
- [ ] **D123** Build synchronized comparison charts — Paired metrics and independent seed counts visible.
- [ ] **D124** Add ARGUS questions, events and report export — Click evidence to jump to exact event.
- [ ] **D125** Gate F, demo rehearsal — Complete full offline tour with keyboard and mouse.

### W26 · Reliability

- [ ] **D126** Measure CPU, GPU, disk and FPS under load — Save resource table for 1, 4 and 8 worlds where feasible.
- [ ] **D127** Optimize largest measured bottleneck — Compare before/after with identical seed and hashes.
- [ ] **D128** Stress slow writer and storage pause — No gaps after controlled recovery.
- [ ] **D129** Test forced stop and restart during learning — Restore last durable training boundary.
- [ ] **D130** Run 30-minute soak — Document peak use, dropped previews and limits.

### W27 · Research freeze

- [ ] **D131** Pre-register hypotheses, metrics and failure criteria — Commit immutable protocol before final evaluation.
- [ ] **D132** Choose final configs using validation only — Freeze model hashes, maps and budget.
- [ ] **D133** Run paired final forage and carry trials — Save per-seed results and controls.
- [ ] **D134** Run paired message and shelter trials — Save intact, shuffled, removal and weather comparisons.
- [ ] **D135** Audit experiment completeness — Flag missing replicates and prevent test-set retuning.

### W28 · Analysis

- [ ] **D136** Compute paired effects and intervals — Verify calculations on small known samples.
- [ ] **D137** Analyze failures, deaths and outliers — Preserve representative negative replays.
- [ ] **D138** Review all discovery labels — Remove claims unsupported by interventions.
- [ ] **D139** Finalize report with figures and resource costs — Every figure has a source query and config.
- [ ] **D140** Gate G, evidence freeze — Verify hashes and archive selected run set locally.

### W29 · Distribution

- [ ] **D141** Write quickstart, controls and troubleshooting — New folder can launch CPU replay.
- [ ] **D142** Document architecture, schemas, algorithm and limitations — Cross-check docs against actual commands.
- [ ] **D143** Build local demo bundle and checksums — No private paths, secrets or oversized logs.
- [ ] **D144** Test clean install and offline runtime — Replay and report work without network.
- [ ] **D145** Review dependency licenses and release permissions — List included licenses and unresolved user decisions.

### W30 · Launch and handoff

- [ ] **D146** Record short demo and captions if storage permits — Show learned and control behavior side by side.
- [ ] **D147** Prepare portfolio case study — Use measured outcomes only and describe individual contribution.
- [ ] **D148** Run full regression, migration and recovery suite — Save final verification log and open issues.
- [ ] **D149** Rehearse handoff from STATUS alone — Follow fresh-start instructions and fix missing steps.
- [ ] **D150** Gate H, local release — Tag verified commit, package source and demo, document backlog or block release.

