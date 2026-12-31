%% CC-NODE State-Space Verification & MIMO Singular Value Analysis (Result 3)
clear; clc; close all;

script_dir = fileparts(mfilename('fullpath'));
results_dir = fullfile(script_dir, '..', 'results');

mat_files = { ...
    fullfile(results_dir, 'dream4_net1_linear_system.mat'), ...
    fullfile(results_dir, 'irma_linear_system.mat'), ...
    fullfile(results_dir, 'gbm_suva5_linear_system.mat') ...
};

for f_idx = 1:numel(mat_files)
    mat_file = mat_files{f_idx};
    if ~isfile(mat_file)
        fprintf('Skipping missing file: %s\n', mat_file);
        continue;
    end
    data = load(mat_file);
    [~, base_name, ~] = fileparts(mat_file);
    clean_name = strrep(base_name, '_', ' ');

    A = double(data.A);
    B = double(data.B);
    C = double(data.C);
    D = double(data.D);
    n_genes = size(A, 1);

    sys = ss(A, B, C, D);
    poles = eig(sys);
    fprintf('\n==================================================\n');
    fprintf('SYSTEM: %s\n', base_name);
    fprintf('Max Re(pole) = %.4f (Hurwitz stable: %d)\n', max(real(poles)), all(real(poles) < 0));
    disp('State Matrix A (Learned Gene Jacobian):');
    disp(round(A, 3));
    disp('Input Matrix B (Therapeutic Target Susceptibility):');
    disp(round(B, 3));

    if isfield(data, 'gene_names')
        gnames = cellstr(data.gene_names);
    else
        gnames = arrayfun(@(i) sprintf('G%d', i), 1:n_genes, 'UniformOutput', false);
    end

    if isfield(data, 'top2_indices_1based')
        top2 = double(data.top2_indices_1based(:))';
    elseif isfield(data, 'top2_indices')
        top2 = double(data.top2_indices(:))' + 1;
    else
        top2 = 1:min(2, n_genes);
    end
    top2 = top2(top2 >= 1 & top2 <= n_genes);
    if isempty(top2)
        top2 = 1:min(2, n_genes);
    end
    sys_top2 = sys(top2, :);

    if isfield(data, 'traj_reprogrammed')
        traj = double(data.traj_reprogrammed);
    elseif isfield(data, 'traj_controlled')
        traj = double(data.traj_controlled);
    else
        traj = [];
    end

    if ~isempty(traj)
        if isfield(data, 't_grid')
            t_vals = double(data.t_grid(:));
        elseif isfield(data, 't_eval')
            t_vals = double(data.t_eval(:));
        else
            t_vals = linspace(0, 1, size(traj, 1))';
        end
        if size(traj, 1) ~= numel(t_vals) && size(traj, 2) == numel(t_vals)
            traj = traj';
        end
    end

    fig = figure('Name', base_name, 'Position', [60, 60, 1280, 820], 'Color', 'w');

    subplot(2, 2, 1);
    pzmap(sys);
    grid on;
    title([clean_name ' - Pole-Zero Map (Re < 0)']);

    subplot(2, 2, 2);
    sigma(sys);
    grid on;
    title('MIMO Bode Magnitude (Low-Pass Noise Rejection)');

    subplot(2, 2, 3);
    step(sys_top2, 10);
    grid on;
    title('Step Response (Top-2 Controlled Targets)');

    subplot(2, 2, 4);
    if ~isempty(traj)
        plot(t_vals, traj, 'LineWidth', 1.8);
        grid on;
        xlabel('Time (scaled)');
        ylabel('Gene Expression');
        title('Controlled Nonlinear Reprogramming');
        if numel(gnames) == size(traj, 2)
            legend(gnames, 'Location', 'best');
        end
    else
        text(0.5, 0.5, 'No trajectory field in .mat', 'HorizontalAlignment', 'center');
        axis off;
    end

    out_png = fullfile(results_dir, [base_name '_matlab_verification.png']);
    saveas(fig, out_png);
    fprintf('Saved verification plot: %s\n', out_png);
end
