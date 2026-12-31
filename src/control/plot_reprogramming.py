import sys
import os
# Ensure project root is in python search path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import numpy as np
import matplotlib.pyplot as plt
from src.control.sparse_reprogrammer import run_sparse_control_discovery
from scipy.integrate import solve_ivp

def plot_reprogramming():
    u_optimal, top_targets = run_sparse_control_discovery()
    num_genes, num_steps = u_optimal.shape
    time_horizon = 24.0
    dt = time_horizon / num_steps
    time_points = np.linspace(0, time_horizon, num_steps)

    x_disease = np.array([3.2, 4.1, 2.8, 3.9, 2.5, 3.0, 1.8, 2.2, 1.5, 3.1])
    x_healthy = np.array([0.8, 0.5, 0.9, 0.4, 1.0, 0.7, 1.1, 0.8, 1.2, 0.6])

    def dynamic_model(t, x, u_t):
        return -0.4 * x + 0.05 * np.roll(x, 1) + u_t

    # Simulate Trajectory under Optimal Control
    x_curr = x_disease.copy()
    trajectory = [x_curr]
    for k in range(num_steps):
        u_k = u_optimal[:, k]
        sol = solve_ivp(lambda t, x: dynamic_model(t, x, u_k), [0, dt], x_curr)
        x_curr = sol.y[:, -1]
        trajectory.append(x_curr)

    traj = np.array(trajectory)
    t_full = np.linspace(0, time_horizon, num_steps + 1)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    # Subplot 1: Cell State Trajectories
    ax1.plot(t_full, traj[:, top_targets[0]], 'r-', linewidth=2.5, label=f"Target 1 (Gene_{top_targets[0]+1})")
    ax1.plot(t_full, traj[:, top_targets[1]], 'b-', linewidth=2.5, label=f"Target 2 (Gene_{top_targets[1]+1})")
    ax1.plot(t_full, traj[:, 0], 'k--', alpha=0.5, label="Untargeted Bystander Gene")
    ax1.axhline(y=x_healthy[top_targets[0]], color='r', linestyle=':', label="Healthy Target Baseline")
    ax1.set_ylabel("Gene Expression Level", fontsize=11)
    ax1.set_title("In-Silico Cell Reprogramming: Disease Attractor Steering to Healthy State", fontsize=13)
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend(loc='upper right')

    # Subplot 2: Computed Drug Dosage Profiles
    ax2.step(time_points, u_optimal[top_targets[0], :], 'r-', where='post', linewidth=2, label=f"u*(t) for Gene_{top_targets[0]+1}")
    ax2.step(time_points, u_optimal[top_targets[1], :], 'b-', where='post', linewidth=2, label=f"u*(t) for Gene_{top_targets[1]+1}")
    ax2.set_xlabel("Time (Hours)", fontsize=11)
    ax2.set_ylabel("Therapeutic Actuation u*(t)", fontsize=11)
    ax2.set_title("Sparse Optimal Control Dosage Schedule (Off-Target Genes = 0)", fontsize=13)
    ax2.grid(True, linestyle='--', alpha=0.6)
    ax2.legend(loc='lower right')

    plt.tight_layout()
    os.makedirs("experiments", exist_ok=True)
    plt.savefig("experiments/reprogramming_dosage_trajectory.png", dpi=300)
    print("\n✅ Reprogramming trajectory plot saved to: experiments/reprogramming_dosage_trajectory.png")
    plt.show()

if __name__ == "__main__":
    plot_reprogramming()
