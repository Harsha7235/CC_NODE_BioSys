# CC-NODE-BioSys: Contraction-Constrained Neural ODEs for Biological Reprogramming

A physics-informed, stability-certified framework for inferring continuous-time Gene Regulatory Network (GRN) vector fields and discovering minimal master-regulator reprogramming cocktails.

## Foundational Literature & Novelty
1. **Contraction Theory for Nonlinear Stability & Learning-Based Control** — H. Tsukamoto, S.-J. Chung, J.-J. E. Slotine (*Annual Reviews in Control*, 2021).
   - Enforces incremental exponential stability via symmetric Jacobian contraction ($\lambda_{\max}(\text{sym}(\partial f_\theta/\partial x)) \le -\alpha$) and provides bounded generalization tubes against learning and perturbation errors.
2. **Neural Ordinary Differential Equations** — R. T. Q. Chen, Y. Rubanova, J. Bettencourt, D. Duvenaud (*NeurIPS*, 2018).
   - Parameterizes continuous-time transcriptional dynamics $\dot{x}(t) = f_\theta(x(t))$ integrated with adaptive ODE solvers (`dopri5`).
3. **Epigenetic Reprogramming in Glioblastoma & Transcriptomic Vector Fields** — M. L. Suva et al. (*Cell*, 2014) & X. Qiu et al. / Dynamo (*Cell*, 2022).
   - Models multi-attractor transitions between stem-like Tumor-Propagating Cells (TPCs) and Differentiated Glioblastoma Cells (DGCs) using local-basin contraction and two-stage sparse optimal control.

## Repository Structure
- `src/data/` — Coherent preprocessors for **DREAM4 Size 10**, **IRMA** (Cantone et al. 2009), and **GSE57872** (Patel et al. 2014 scRNA-seq DPT trajectories).
- `src/models/cc_node.py` — `GeneNetworkVectorField` (biophysical linear decay bias + neural residual) and exact batch Jacobian contraction regularizer.
- `src/control/optimal_reprogramming.py` — Two-stage RK4 + L-BFGS-B sparse $L_1$ optimal control target discovery (`S_target` sparsity + minimal-set dosage refinement).
- `src/train_dream4.py`, `src/train_irma.py`, `src/train_gbm.py` — Ablation benchmarks (`Unconstrained NODE` vs. `CC-NODE`) and `.mat`/`.json`/`.csv` exports.
- `matlab/analyze_cell_control.m` — MATLAB state-space verification (`pzmap`, `bodeplot`, `step`, and nonlinear reprogramming trajectories).

## Quickstart
```bash
python -m src.train_dream4 --all-nets --variant noisy --epochs 400 --lambda-c 0.5 --alpha-margin 0.25
python -m src.train_irma
python -m src.train_gbm
```
