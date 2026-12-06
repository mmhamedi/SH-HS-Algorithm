# SH-HS: Success-History Adaptive Harmony Search

Code, raw results and manuscript for the paper *"SH-HS: A Success-History Adaptive Harmony Search with Spread-Based Bandwidth and Lévy Exploration for Continuous and Constrained Engineering Optimization"*.

SH-HS extends Harmony Search (HS) with:
1. success-history adaptation of HMCR, PAR and a bandwidth scale (improvement-weighted Lehmer means),
2. a bandwidth proportional to the per-dimension spread of the harmony memory,
3. best-guided pitch adjustment with a rare Lévy jump,
4. a stagnation-triggered restart that resets the parameter memories,
5. a short final refinement phase ((1+1)-ES around the best solution, last 15% of the budget).

The paper compares SH-HS with HS, IHS and GHS on 23 classical benchmark functions, 4 shifted/rotated functions (SR-Ellip, SR-Rastr, SR-Ackley, SR-Rosen) and 3 constrained engineering problems (spring, pressure vessel, welded beam), 30 runs and 30,000 function evaluations each, plus a 6-variant ablation study.

## Installation
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Repository layout
| File | Purpose |
|---|---|
| `bench.py` | Benchmark functions F1–F23, SR-functions (ids 211–214; ids 201–204 are the development instance used only for design), engineering problems with static penalty (ids 101–103), bounds and best-known values |
| `algos.py` | Numba implementations: `hs_run` (HS, IHS, GHS and SH-HS with ablation flags), plus `pso_run`, `gwo_run`, `woa_run` (see note below) |
| `run.py` | Runs HS, IHS, GHS, PSO, GWO, WOA (and an early SH-HS version) → `res.pkl` |
| `run2.py` | Runs the intermediate SH-HS version with restart → `res2.pkl` |
| `run3.py` | Runs the final SH-HS (restart + refinement), its ablations A1–A5, and the SR-functions for all algorithms → `res3.pkl` |
| `analyze.py` | Friedman ranks, Wilcoxon rank-sum tests, convergence and box plots (`conv.png`, `box.png`) |
| `build.py` | Builds the manuscript `HS_Q4_paper.docx` from the results |
| `res.pkl` | Merged raw results (all runs, convergence curves, run times) |
| `supplementary_results.csv` | Mean, std, best, worst, median, p-values and run time for every problem and algorithm |

## Reproducing the results
```bash
python run.py        # baselines, ~10 min on one CPU core
python run2.py
python run3.py       # final SH-HS, ablations and SR-functions
```
The three result files were merged into one `res.pkl` before analysis: the early SH-HS entry from `res.pkl` is renamed `A6:no-refine` (restart without refinement) and the entries `SH-HS`, `A1`–`A5` come from `res3.pkl`; the SR-function entries come from `res3.pkl` as well. Then:
```bash
python analyze.py    # statistics + figures (main comparison: HS, IHS, GHS, SH-HS)
python build.py      # manuscript
```
Seeds are 1000–1029 for every algorithm and problem, so results are reproducible.

## Notes
- The code also contains PSO, GWO and WOA. They are **not** part of the reported comparison in the manuscript, which is restricted to the HS family.
- Settings of the baselines: HS (HMS=30, HMCR=0.9, PAR=0.3, bw=0.01·range), IHS (HMCR=0.95, PAR 0.01→0.99, bw 0.05·range→1e-4·range, exponential), GHS (HMCR=0.9, PAR 0.01→0.99, best-guided pitch). SH-HS settings are listed in Table 2 of the paper.
- The restart patience (50 generations) and the refinement fraction (15%) were chosen after preliminary runs that included F1–F23; only the SR-functions are held-out instances.
- Engineering problems use a static quadratic penalty (1e7·Σ max(0,g)²).