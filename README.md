# LATTICE

Code for the manuscript "Ledger-Anchored Path Tomography with Separating Probes and E-Value Control for Insider Identification in Wireless Sensor Network Routing".

LATTICE identifies insider relays in multi-hop wireless sensor networks from endpoint-signed, ledger-committed path counters. It combines link-compensated penalised binomial tomography, a conservative e-process per relay, e-BH quarantine at a declared false discovery rate, and a separating probe plane in the routing controller.

## Files

| File | Contents |
|---|---|
| `lattice.py` | Packet-level epoch simulator (channel, radio energy, adversary), the LATTICE evidence contract and routing controller, and six baselines (ETX-SP, WD-Beta, BRT, BC-ML, QL-Route, Tomo-LS) |
| `experiments.py` | BC-ML training, threshold tuning on validation seeds, experiments E1 to E5 and E9 |
| `extras.py` | Detection curves, e-process trajectories and Ville check, consensus cost model, contract scaling, statistical tests, estimate accuracy, per-node energy |
| `plots.py` | Result figures (grayscale) |
| `diagrams.py` | Architecture and mechanism diagrams |
| `LATTICE_Colab.ipynb` | Self-contained notebook that runs everything on the free Colab tier |
| `requirements.txt` | Python dependencies |

## Running

```bash
pip install -r requirements.txt
FAST=0 python experiments.py   # full protocol, about 20 to 40 min on 2 cores
python extras.py
python diagrams.py
python plots.py
```

Set `FAST=1` for a quick check with 4 test seeds. Results are written to `results/` as JSON and figures to `figs/`.

## Protocol

Seeds 300 to 311 train BC-ML, seeds 500 to 505 tune baseline thresholds, and seeds 1000 to 1019 produce every reported number. Each seed fixes the topology, the insider set and the channel realisation, so no node or attacker appears in more than one group. LATTICE uses alpha = 0.05 and z = 1 without tuning.

## Mapping to the manuscript

| Manuscript item | Source |
|---|---|
| Main comparison table, Fig. 3, statistics table | `results/E1.json`, `results/stats.json` |
| Ablation table and figure | `results/E2.json` |
| Sensitivity table and figure | `results/E3.json`, `results/E9.json` |
| Attack-type figure and table | `results/E4.json` |
| Generalisation table | `results/E5.json` |
| Detection curves | `results/curves.json` |
| E-process trajectories, Ville check, map | `results/traj.json`, `results/ville.json` |
| Ledger and consensus cost | `results/consensus.json`, `results/E1.json` |
| Estimate accuracy | `results/estimates.json` |
| Per-node energy | `results/energy.json` |
