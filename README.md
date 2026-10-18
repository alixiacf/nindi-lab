# NINDI — Interactive Simulator (code bundle)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23448323.svg)](https://doi.org/10.5281/zenodo.23448323)

Code and data accompanying the paper **"NINDI: Morphogenic Modeling via Spatial Phase Automata — Emergent Coacervate Structures and Phase-Gated Steering in Mobile Kuramoto Networks"** (IA-ismo LAB).

NINDI (*Non-symbolic Internal-phase Navigation for Dynamical Individuals*) is a continuous, gridless spatial automaton: active particles modulate their heading angular velocity in direct response to local Kuramoto phase dissonance, at strictly constant cruising speed. The same rule that drives the particles synthesizes the emergent macro-entities — self-assembled coacervates: **the NINDIs**.

## Repository structure

```
code/
├── README.md               this file
├── nindis_lab_v5.html      interactive simulator — self-contained, vanilla JS, zero dependencies
├── nindis_server.py        optional GPU backend (PyTorch/CUDA) + stdlib WebSocket feed
├── start_server.sh         launches the GPU backend (logs to /tmp/opencode/nindis_server.log)
├── stop_server.sh          stops it and verifies the port is free
└── data/                   consolidated CSV data behind the results reported in the paper
```

The CSVs in `data/` are the per-seed outputs of the experimental batteries behind the paper's Section 3 (kinetic milestones, event telemetry, radial anchoring A_rad, stationary state, nucleation statistics). They are shipped as the data of record for the published results; the batteries themselves and the raw per-run artifacts are not part of this repository.

## What each piece does

- **`nindis_server.py`** — the model itself, vectorized on the GPU (torch tensors: pairwise distance matrix, neighborhood mask, phase-dissonance matrix per step), plus a dependency-free WebSocket server that streams the full state (positions, phases, derivatives, N×N matrices) to the browser at ~120 ticks/s, with per-client send queues (a slow/dead client is pruned instead of throttling the loop) and ping/pong keepalive. It also serves `nindis_lab_v5.html` at `/` and `/v5`.
- **`nindis_lab_v5.html`** — the same model implemented in JavaScript, running fully client-side, plus the whole laboratory: real-time N×N matrix heatmaps, order-parameter plots, cluster tracker with persistent identities, event feed, particle inspector, contact-details panel (Δθ vs chorus + torque sparkline), presets, and CSV export.
- **`start_server.sh` / `stop_server.sh`** — convenience launchers for the GPU backend.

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
- **▶ Run experiment series** (one click): launches the full battery — N ∈ {20, 50, 100, 150, 200, 250, 300} under the Coacervates preset, 1000 ticks per run (configurable), auto-pause + auto-download of all artifacts per run (`series` CSV, `matrices` CSV, and a `resumen.txt` with one line per checkpoint: integration tick (C=1: only NINDIs, zero free particles), t=5000, t=10000 and final — each line carries NINDI count, size vector, C, mean R_c, event counters and drift), then advances to the next N. Designed for unattended screen recording.
- **⤓ CSV series** exports the MACRO time series of the current run (cleared by New/Reset): one row per tick with R, ψ, C (coacervated fraction, M=3), N_clustered, n_clusters, max/mean cluster size, mean R_c, cumulative captures/escapes/mergers/exchanges, and mean cluster-centroid drift — the behavioral record linked to your video, with the exact preset fingerprint and seed in the header.

## B. Run with the GPU backend (optional)

Requirements: Python ≥ 3.9 and PyTorch (CUDA recommended — the code falls back to CPU automatically). No other packages are required: the WebSocket server uses only the standard library.

```bash
bash start_server.sh      # or: python nindis_server.py
```

Then open `http://localhost:8765/v5` and select `Engine: GPU · PyTorch (artai_gpu)`. The server integrates the model on the GPU and streams positions, phases, per-particle derivatives and the full N×N matrices to the browser at ~120 ticks/s. Stop with `bash stop_server.sh`.

- `/` and `/v5` both serve the simulator; the header selector switches between the JS (browser) engine and the GPU (server) engine without reloading.
- With the `Coacervates` preset active, the swarm self-assembles into a reproducible number (~10) of coacervates, with the phase-gated capture/escape dynamics characterized in the paper.

## Reproducibility notes

- Every rendered view (R(t), C(t), matrices, event feed) is computed from the same state the integrator writes — the CSV snapshot reproduces the last step offline, so the paper figures can be recomputed from exports.
- Update order per tick (Euler–Cromer, Δt = 0.04): θ → φ → v (re-normalized to constant speed S) → x; toroidal minimal-image distances recomputed every step.
- The JS engine and the PyTorch engine implement the identical model (parity verified on the phagocytosis/scattering gate).
- The CSVs in `data/` were produced by the paper's automated batteries (instrumented JS-engine telemetry plus GPU launches, 3 seeds per condition); re-running the batteries with the same seeds reproduces them.

## Declaration of AI usage

This code and the data pipelines that produced `data/` were co-developed with the AI assistant **GLM-5.3-Flash** (Z.ai), operating under the direction, supervision and final decision-making of the corresponding author. The AI contributed: simulator implementation (JS engine, PyTorch CUDA backend, WebSocket protocol), experimental battery design and execution, statistical verification against NumPy references, and drafting assistance. All scientific claims in the paper were validated against the code as the source of truth. The human author reviewed, corrected and approved every component.

## Citation & DOI

- Paper: *NINDI: Morphogenic Modeling via Spatial Phase Automata* (preprint, arXiv — DOI to be assigned).
- Code: archived on Zenodo — [DOI 10.5281/zenodo.23448323](https://doi.org/10.5281/zenodo.23448323) (versioned: the current release is v1.1.0).
- Contact: IA-ismo LAB — Alicia Colmenero Fernández.
