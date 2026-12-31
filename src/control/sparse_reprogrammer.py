import numpy as np
from scipy.optimize import minimize
from scipy.integrate import solve_ivp

def run_sparse_control_discovery(num_genes=10, time_horizon=24.0, num_steps=12):
    dt = time_horizon / num_steps
    x_disease = np.array([3.2, 4.1, 2.8, 3.9, 2.5, 3.0, 1.8, 2.2, 1.5, 3.1])
    x_healthy = np.array([0.8, 0.5, 0.9, 0.4, 1.0, 0.7, 1.1, 0.8, 1.2, 0.6])

    def dynamic_model(t, x, u_t):
        decay = -0.4 * x
        interaction = 0.05 * np.roll(x, 1)
        return decay + interaction + u_t

    def objective(u_flat):
        u_matrix = u_flat.reshape((num_genes, num_steps))
        x_curr = x_disease.copy()
        trajectory = [x_curr]
        for k in range(num_steps):
            u_k = u_matrix[:, k]
            sol = solve_ivp(lambda t, x: dynamic_model(t, x, u_k), [0, dt], x_curr)
            x_curr = sol.y[:, -1]
            trajectory.append(x_curr)
        x_terminal = trajectory[-1]
        terminal_error = np.sum((x_terminal - x_healthy) ** 2) * 50.0
        l2_energy = 0.01 * np.sum(u_matrix ** 2)
        l1_sparsity = 10.0 * np.sum(np.abs(u_matrix))
        return terminal_error + l2_energy + l1_sparsity

    u0 = np.zeros(num_genes * num_steps)
    bounds = [(-2.0, 2.0) for _ in range(num_genes * num_steps)]
    print("Solving L1 Sparse Optimal Control...")
    res = minimize(objective, u0, method='L-BFGS-B', bounds=bounds, options={'maxiter': 80})
    optimal_u = res.x.reshape((num_genes, num_steps))
    gene_efforts = np.sum(np.abs(optimal_u), axis=1)
    top_2_targets = np.argsort(gene_efforts)[-2:][::-1]

    print("\n================ TARGET DISCOVERY RESULTS ================")
    for rank, gene_idx in enumerate(top_2_targets, 1):
        print(f"  Rank {rank}: Gene_{gene_idx + 1} (Control Energy: {gene_efforts[gene_idx]:.2f})")
    return optimal_u, top_2_targets

if __name__ == "__main__":
    run_sparse_control_discovery()
