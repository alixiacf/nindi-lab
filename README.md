# NINDI — Interactive Simulator & Analysis Batteries (code bundle)

Code and experiments accompanying the paper **"NINDI: Morphogenic Modeling via Spatial Phase Automata — Emergent Coacervate Structures and Phase-Gated Steering in Mobile Kuramoto Networks"** (IA-ismo LAB).

NINDI (*Non-symbolic Internal-phase Navigation for Dynamical Individuals*) is a continuous, gridless spatial automaton: active particles modulate their heading angular velocity in direct response to local Kuramoto phase dissonance, at strictly constant cruising speed. The same rule that drives the particles synthesizes the emergent macro-entities — self-assembled coacervates: **the NINDIs**.

## Repository structure

```
code/
├── README.md                this file
├── nindis_lab_v5.html       interactive simulator — self-contained, vanilla JS, zero dependencies
├── nindis_server.py         optional GPU backend (PyTorch/CUDA) + stdlib WebSocket feed
├── start_server.sh          launches the GPU backend (logs to /tmp/opencode/nindis_server.log)
├── stop_server.sh           stops it and verifies the port is free
├── videos/                  supplementary recordings (paper Videos S1 & S2)
│   ├── 1_Coarcervates.mp4        S1 · coacervate formation and saturation
│   ├── 2_Resonance.mp4           S2 · resonance and elastic motion (phase-gating detail)
│   └── README.md                 video descriptions and linkage to battery data
└── bateria/                 analysis batteries: scripts + measured results
    ├── nucleacion.py        nucleation & coarsening battery (Table 4)
    ├── tabla3.py            order-parameter battery incl. A_rad anchoring (Table 3)
    ├── fase_puerta.py       phase-gate battery: Δθ at contact (per-tick resolution)
    ├── nucleacion_NINDI.csv        raw per-run data (20 rows)
    ├── tabla3_definitiva.csv       raw per-run data (15 rows)
    ├── fase_puerta.csv             raw per-event data (thousands of rows)
    ├── RESUMEN.md                  consolidated summary of all batteries (means ± σ)
    ├── tabla3_resumen.md           Table 3 summary
    ├── phase_gate_summary.md       phase-gate summary + destiny analysis
    └── fig_dtheta.png              Δθ distributions: assimilated vs bounced contacts
```

## What each script does

- **`nindis_server.py`** — the model itself, vectorized on the GPU (torch tensors: pairwise distance matrix, neighborhood mask, phase-dissonance matrix per step), plus a dependency-free WebSocket server that streams the full state (positions, phases, derivatives, N×N matrices) to the browser at ~120 ticks/s, with per-client send queues (a slow/dead client is pruned instead of throttling the loop) and ping/pong keepalive.
- **`nindis_lab_v5.html`** — the same model implemented in JavaScript, running fully client-side, plus the whole laboratory: real-time N×N matrix heatmaps, order-parameter plots, cluster tracker with persistent identities, event feed, particle inspector, contact-details panel (Δθ vs chorus + torque sparkline), presets, and CSV export.
- **`bateria/nucleacion.py`** — nucleation and coarsening battery: 20 automated runs (N ∈ {50, 100, 200, 300} × 5 seeds, 5 000 ticks each) with uniform full-domain initialization. Measures the consolidation time (t_50 / t_90: first tick where the coacervated fraction crosses 0.5 / 0.9), the cluster-size vectors at consolidation and at the horizon, and the merger/exchange event counters that characterize the coarsening mechanism. Produces `nucleacion_NINDI.csv` and the summary table for the paper's Table 4.
- **`bateria/tabla3.py`** — order-parameter battery: 15 runs (3 phases × 5 seeds × 4 000 ticks). Measures R̄ (Kuramoto order), the coacervated fraction C (paper definition: particles in connected components ≥ 3, link threshold 1.25·R_col), the largest-component fraction, the cluster count, and the radial anchoring A_rad (paper formula, whole-cluster and perimeter-only variants). Produces `tabla3_definitiva.csv` — the definitive numbers for the paper's Table 3.
- **`bateria/fase_puerta.py`** — phase-gate battery: 5 runs × 6 000 ticks with per-tick (2-tick) sampling. Every event where a SOLITARY particle (previous component of size 1) joins a component of size ≥ 3 is logged as a capture, and every event where a member leaves into solitude as an escape — recording Δθ (vs the component chorus) and the steering torque at that instant. Also runs a destiny analysis (does the captured particle bounce within 50 ticks?) and fits the operative Δθ_c by minimum-confusion thresholding. Produces `fase_puerta.csv` and `fig_dtheta.png`.

## CSV data dictionary

### `bateria/nucleacion_NINDI.csv` — one row per run (20 rows)

| column | meaning |
|---|---|
| `run_id` | `N<population>_s<seed>` |
| `N`, `seed` | population size and random seed (torch generator, deterministic) |
| `t_50`, `t_90` | first tick where the coacervated fraction C = N_clustered/N crosses 0.5 / 0.9 |
| `t_nucleation` | literal first tick with ≥1 component ≥ M inside a 200-tick persistence window (≈ trivial at baseline density — kept for transparency) |
| `n_clusters_t50` | number of components ≥ M at t_50 |
| `sizes_t50` | descending size vector of those components (`;`-separated) |
| `n_clusters_5000`, `sizes_5000` | same at the horizon t = 5000 |
| `mergers` | fusion events: two NINDI lineages converge into one component (counted once per absorbed NINDI) |
| `exchanges` | particle transfers between two live NINDIs (no merger) |
| `captures` | free particle (component < M) joins a NINDI |
| `escapes` | NINDI member leaves into solitude |

### `bateria/tabla3_definitiva.csv` — one row per phase × seed (15 rows)

| column | meaning |
|---|---|
| `phase` | Gas / Chimera / Coacervate |
| `R_mean`, `R_sd` | Kuramoto order parameter: mean and σ over the second half of the run |
| `C_paper_M3` | coacervated fraction (components ≥ 3) at the final snapshot |
| `C_max` | largest-component fraction at the final snapshot |
| `n_clusters` | number of components ≥ 3 at the final snapshot |
| `A_rad_total` | radial anchoring A_rad averaged over ALL cluster members (paper formula: mean of v̂_i·r̂_i, toroidal) |
| `A_rad_perim` | A_rad restricted to perimeter particles (distance to centroid > 0.7·R_max) |

### `bateria/fase_puerta.csv` — one row per contact event

| column | meaning |
|---|---|
| `seed`, `t` | seed and tick of the event |
| `event_type` | `capture` (solitary particle, previous component of size 1, joins a component ≥ 3) or `escape` (component member leaves into solitude) |
| `particle`, `cluster` | particle id and the component/lineage involved |
| `dtheta` | \|Δθ\| between the particle phase and the component chorus (mean phase) at the contact snapshot |
| `torque` | \|dφ/dt\| experienced by the particle at that tick (the steering it received) |

## A. Run standalone (no server, no install)

Open `nindis_lab_v5.html` in any modern browser — double-click works; no web server needed.

- **Presets** (Parameters panel) load the exact reference parameter sets of the code:
  - `Gas` → K_θ = 0, K_v = 1.0
  - `Chimera` → K_θ = 1.3, K_v = 3.0
  - `Coacervates` → K_θ = 8.0, K_v = 8.0, F = 8.0, S = 2.5, s_force = −1 (invert force)
- **Click a particle** to select it: the step matrices (M¹ distances, M² neighborhood mask, M³ coupling), the particle inspector, and the contact-details panel (Δθ vs chorus, torque dφ/dt, dθ/dt) update live.
- **Color by phase θ** (checkbox) toggles between cluster-identity coloring and the HSV phase field — this reveals the Kuramoto coupling in the swarm.
- **Event feed** records every capture/escape with the phase difference Δθ and the torque at the instant of contact (the empirical phase gate Δθ_c).
- **⤓ CSV matrices** exports the last integrated step (dist_ij, mask_ij, sin_ij in long format + per-particle state + cluster table) for offline verification against NumPy.

## B. Run with the GPU backend (optional)

Requirements: Python ≥ 3.9 and PyTorch (CUDA recommended — the code falls back to CPU automatically). No other packages are required: the WebSocket server uses only the standard library.

```bash
bash start_server.sh      # or: python nindis_server.py
```

Then open `http://localhost:8765/v5` and select `Engine: GPU · PyTorch (artai_gpu)`. The server integrates the model on the GPU and streams positions, phases, per-particle derivatives and the full N×N matrices to the browser at ~120 ticks/s. Stop with `bash stop_server.sh`.

- `/` and `/v5` both serve the simulator; the header selector switches between the JS (browser) engine and the GPU (server) engine without reloading.
- With the `Coacervates` preset active, the swarm self-assembles into a reproducible number (~10) of coacervates, with the phase-gated capture/escape dynamics measured in the battery below.

## Measured results shipped with this bundle (see `bateria/RESUMEN.md`)

- **Nucleation/coarsening** — n@5000: 4.2±0.7 / 8.6±1.4 / 15.4±1.0 / 19.8±1.7 clusters for N = 50/100/200/300; consolidation time t_50 scales monotonically with density; the mergers/exchanges ratio (< 1 in all populations) quantifies the coarsening mechanism.
- **Order parameters** (Gas / Chimera / Coacervate): R̄ = 0.241 / 0.773 / 0.922; coacervated fraction C = 0.51 / 0.34 / 1.00; perimeter radial anchoring **A_rad = 0.994 ± 0.003** in the coacervate phase.
- **Phase gate** — during assembly (t < 300): captures at median Δθ = 0.035 rad vs escapes at 0.235 rad (4.8:1), consistent with Δθ_c ≈ 0.15 rad; in the consolidated steady state the membrane is closed (zero solitary-particle events per tick).
- **Traction threshold** (R_col sweep at the Coacervates preset): the coacervate survives down to R_col/R_eco ≈ 0.125 — i.e. **R_col ≳ R_eco/8** — and dissolves below (R_col/R_eco = 0.10 → C = 0.40).

## Reproducibility notes

- Every rendered view (R(t), C(t), matrices, event feed) is computed from the same state the integrator writes — the CSV snapshot reproduces the last step offline, so the paper figures can be recomputed from exports.
- Update order per tick (Euler–Cromer, Δt = 0.04): θ → φ → v (re-normalized to constant speed S) → x; toroidal minimal-image distances recomputed every step.
- The JS engine and the PyTorch engine implement the identical model (parity verified on the phagocytosis/scattering gate).
- Each battery script prints its preset fingerprint and seed list in the CSV header; re-running it reproduces the deposited results.

## Declaration of AI usage

This code and the analysis batteries were co-developed with the AI assistant **GLM-5.3-Flash** (Z.ai), operating under the direction, supervision and final decision-making of the corresponding author. The AI contributed: simulator implementation (JS engine, PyTorch CUDA backend, WebSocket protocol), analysis battery design and execution, statistical verification against NumPy references, and drafting assistance. All scientific claims in the paper were validated against the code as the source of truth. The human author reviewed, corrected and approved every component.

## Citation & DOI

- Paper: *NINDI: Morphogenic Modeling via Spatial Phase Automata* (preprint, arXiv — DOI to be assigned).
- Code: this repository is mirrored on Zenodo with a versioned DOI (to be assigned).
- Contact: IA-ismo LAB — Alicia Colmenero Fernández.
