import numpy as np
import os
from scipy.integrate import solve_ivp

def hill_kinetics_grn(t, x, A_adj, alpha, beta, K, n):
    num_genes = len(x)
    dx = np.zeros(num_genes)
    for i in range(num_genes):
        prod_term = alpha[i]
        for j in range(num_genes):
            if A_adj[j, i] == 1:
                prod_term *= (x[j]**n) / (K**n + x[j]**n + 1e-6)
            elif A_adj[j, i] == -1:
                prod_term *= (K**n) / (K**n + x[j]**n + 1e-6)
        dx[i] = prod_term - beta[i] * x[i]
    return dx

def generate_dream4_synthetic_dataset(output_path="data/dream4_10gene.npz"):
    np.random.seed(42)
    num_genes = 10
    A_adj = np.zeros((num_genes, num_genes))
    A_adj[0, 1] = 1;  A_adj[1, 0] = -1
    A_adj[1, 2] = 1;  A_adj[2, 3] = -1
    A_adj[3, 0] = 1;  A_adj[4, 5] = 1
    A_adj[5, 4] = -1; A_adj[6, 7] = 1
    A_adj[8, 9] = -1; A_adj[9, 1] = 1

    alpha = np.array([1.5, 2.0, 1.2, 1.8, 1.4, 1.7, 1.3, 1.6, 1.1, 1.5])
    beta  = np.array([0.4, 0.5, 0.3, 0.45, 0.35, 0.4, 0.3, 0.5, 0.25, 0.4])
    K = 1.0
    n = 2

    t_span = (0.0, 20.0)
    t_eval = np.linspace(0.0, 20.0, 41)
    all_trajectories = []

    for run in range(5):
        x0 = np.random.uniform(0.5, 3.5, size=num_genes)
        sol = solve_ivp(
            fun=lambda t, x: hill_kinetics_grn(t, x, A_adj, alpha, beta, K, n),
            t_span=t_span, y0=x0, t_eval=t_eval, method='RK45'
        )
        noisy = sol.y.T + np.random.normal(0, 0.05, sol.y.T.shape)
        noisy = np.clip(noisy, 0, None)
        all_trajectories.append(noisy)

    dataset = {
        'time': t_eval,
        'trajectories': np.array(all_trajectories),
        'adjacency': A_adj,
        'gene_names': [f"Gene_{i+1}" for i in range(num_genes)]
    }
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    np.savez(output_path, **dataset)
    print(f"Dataset saved to: {output_path}")
    print(f"Trajectory Shape: {dataset['trajectories'].shape}")

if __name__ == "__main__":
    generate_dream4_synthetic_dataset()
