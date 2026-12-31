%% CC-NODE State-Space Verification & Bode Analysis (DREAM4 / IRMA / GBM)
clear; clc; close all;

mat_files = { ...
    fullfile('..', 'results', 'dream4_net1_linear_system.mat'), ...
    fullfile('..', 'results', 'irma_linear_system.mat'), ...
    fullfile('..', 'results', 'gbm_suva5_linear_system.mat') ...
};

for f_idx = 1:numel(mat_files)
    mat_file = mat_files{f_idx};
    if ~isfile(mat_file)
        fprintf('Skipping missing file: %s\n', mat_file);
        continue;
    end

    data = load(mat_file);
    [~, base_name, ~] = fileparts(mat_file);
    sys = ss(double(data.A), double(data.B), double(data.C), double(data.D));
    poles = eig(sys);
    fprintf('\n=== %s ===\n', base_name);
    fprintf('Max Re(pole) = %.4f (Strictly Hurwitz: %d)\n', max(real(poles)), all(real(poles) < 0));
    fprintf('Controllability rank = %d / %d\n', rank(ctrb(sys)), size(data.A, 1));

    fig = figure('Name', base_name, 'Position', [80, 80, 1200, 800]);
    subplot(2, 2, 1);
    pzmap(sys); grid on; title([strrep(base_name, '_', ' ') ' - Pole-Zero Map']);

    subplot(2, 2, 2);
    bodeplot(sys); grid on; title('Frequency Response (Bode Plot)');

    subplot(2, 2, 3);
    step(sys, 10); grid on; title('Linearized Step Response');

    subplot(2, 2, 4);
    plot(data.t_grid, data.traj_reprogrammed, 'LineWidth', 1.8); grid on;
    xlabel('Time (scaled)'); ylabel('Gene Expression');
    title('Controlled Nonlinear Reprogramming Trajectory');

    out_png = fullfile('..', 'results', [base_name '_matlab_verification.png']);
    saveas(fig, out_png);
    fprintf('Saved verification plot -> %s\n', out_png);
end
