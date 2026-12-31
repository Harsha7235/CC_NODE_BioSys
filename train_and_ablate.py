import torch
import numpy as np
import scipy.io as sio
import os
from src.models.cc_node import ContractionConstrainedNODE

def run_experiment(lambda_contraction=0.2, epochs=200):
    data = np.load("data/dream4_10gene.npz")
    trajectories = torch.tensor(data['trajectories'], dtype=torch.float32)
    time_steps = torch.tensor(data['time'], dtype=torch.float32)
    num_genes = 10

    train_traj = trajectories[0]
    x0_train = train_traj[0, :]

    model = ContractionConstrainedNODE(num_genes=num_genes, hidden_dim=64, alpha_margin=0.01)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    print(f"Training CC-NODE Model...")
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        pred_traj = model(x0_train, time_steps)
        mse_loss = torch.mean((pred_traj - train_traj) ** 2)
        c_loss = model.compute_contraction_loss(pred_traj[::4, :])
        total_loss = mse_loss + lambda_contraction * c_loss
        total_loss.backward()
        optimizer.step()

    export_to_matlab(model)
    return model

def export_to_matlab(model, filename="matlab/cc_node_jacobian.mat"):
    model.eval()
    x_test = torch.ones(10, requires_grad=True)
    dx = model.vector_field(0.0, x_test)
    jacobian = torch.zeros(10, 10)
    for i in range(10):
        grad_out = torch.zeros(10)
        grad_out[i] = 1.0
        g = torch.autograd.grad(dx, x_test, grad_outputs=grad_out, retain_graph=True)[0]
        jacobian[i, :] = g
        
    A_matrix = jacobian.detach().numpy()
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    # Save as native MATLAB .mat file
    sio.savemat(filename, {'A': A_matrix})
    print(f"\n✅ True trained Jacobian exported to MATLAB format: {filename}")

if __name__ == "__main__":
    run_experiment()
