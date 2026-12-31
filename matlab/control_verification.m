% Automated MATLAB Script for 23AID201 Verification
clear; clc; close all;

fprintf('Loading real trained Jacobian from Python CC-NODE...\n');
load('cc_node_jacobian.mat', 'A');

N = size(A, 1);
fprintf('Loaded A matrix of size: %d x %d\n', N, N);

% Discovered targets from Python: Gene 9 and Gene 7
B = zeros(N, 2);
B(9, 1) = 1.0; % Actuator 1 targets Gene 9
B(7, 2) = 1.0; % Actuator 2 targets Gene 7
C = eye(N);
D = zeros(N, 2);

sys = ss(A, B, C, D);
sys_poles = pole(sys);
disp('Trained System Eigenvalues:');
disp(sys_poles);

if all(real(sys_poles) < 0)
    fprintf('✅ MATHEMATICAL VERIFICATION: All poles in LHP. Real CC-NODE is Stable!\n');
end

figure('Name', 'Pole-Zero Map');
pzmap(sys);
grid on;
title('Complex S-Plane Poles of Trained CC-NODE');

figure('Name', 'Bode Diagram');
bode(sys(9, 1));
grid on;
title('Bode Frequency Response: Gene 9 Channel (Noise Filtering)');
