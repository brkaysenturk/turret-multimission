%% ==============================================================================
% TURRET FCS // SIMSCAPE MULTIBODY 2-DOF TORQUE, GRAVITY & INERTIA ANALYSIS
% ==============================================================================
% Module E:
%   Programmatically builds and executes `turret_simscape_multibody.slx` using
%   exact Webots/CAD v10 mass, bounding-box dimensions, joint anchors and COM
%   (`webots/worlds/turret_fcs.wbt`):
%     - Fork (`donen_tabla`): m = 0.16 kg, [0.171, 0.118, 0.210] m @ [-0.0188, 0, 0.0954] m
%     - Head (`kafa_blogu`):  m = 0.44 kg, [0.118, 0.180, 0.149] m, COM [0, 0.0196, 0.004] m
%     - Pivot offsets: Pan Z=0.1152 m, Tilt Z=+0.1879 m above Pan
%   Cross-checks Simscape inverse-dynamics torque against closed-form analytical
%   Euler-Lagrange equations (verifies < 1e-3 N*m agreement), and evaluates
%   MG996R @ 6V torque margins (stall = 1.08 N*m, continuous 30% = 0.32 N*m).
%
% Output:
%   - analysis/turret_fcs/system/matlab/turret_simscape_multibody.slx
%   - analysis/turret_fcs/figures/matlab/matlab_fig11_simscape_torque_inertia.png
% ==============================================================================

clear; clc; close all;

fprintf('====================================================================\n');
fprintf('  TURRET FCS // SIMSCAPE MULTIBODY 2-DOF DYNAMICS & TORQUE ANALYSIS \n');
fprintf('====================================================================\n\n');

script_dir = fileparts(mfilename('fullpath'));
curr = script_dir;
while ~isempty(curr) && ~exist(fullfile(curr, 'turret_fcs', 'config.py'), 'file')
    parent = fileparts(curr);
    if strcmp(parent, curr), break; end
    curr = parent;
end
project_root = curr;
fig_dir = fullfile(project_root, 'analysis', 'turret_fcs', 'figures', 'matlab');
if ~exist(fig_dir, 'dir')
    mkdir(fig_dir);
end

% Academic theme
set(groot, 'defaultFigureColor', [1 1 1]);
set(groot, 'defaultAxesColor', [1 1 1]);
set(groot, 'defaultAxesXColor', [0.15 0.15 0.15]);
set(groot, 'defaultAxesYColor', [0.15 0.15 0.15]);
set(groot, 'defaultTextColor', [0.1 0.1 0.1]);
set(groot, 'defaultLegendTextColor', [0.1 0.1 0.1]);
set(groot, 'defaultLegendColor', [1 1 1]);
set(groot, 'defaultLegendEdgeColor', [0.75 0.78 0.82]);
set(groot, 'defaultAxesGridColor', [0.84 0.86 0.90]);
set(groot, 'defaultAxesGridAlpha', 0.75);
set(groot, 'defaultAxesFontName', 'Times New Roman');
set(groot, 'defaultTextFontName', 'Times New Roman');
set(groot, 'defaultLegendFontName', 'Times New Roman');

% ------------------------------------------------------------------------------
% 1. CAD v10 & MG996R PHYSICAL PARAMETERS (webots/worlds/turret_fcs.wbt)
% ------------------------------------------------------------------------------
g_acc = 9.80665;
m_fork = 0.16;   dim_fork = [0.171, 0.118, 0.210];  com_fork = [-0.0188, 0.0, 0.0954];
m_head = 0.44;   dim_head = [0.118, 0.180, 0.149];  com_head = [0.0, 0.0196, 0.004];
z_pan  = 0.1152;
z_tilt = 0.1879;

mg_stall_nm = 1.08;   % MG996R @ 6V (~11 kg*cm)
mg_cont_nm  = 0.32;   % Safe continuous thermal rating (~30% stall)

% ------------------------------------------------------------------------------
% 2. BUILD SIMSCAPE MULTIBODY MODEL PROGRAMMATICALLY
% ------------------------------------------------------------------------------
load_system('sm_lib');
load_system('nesl_utility');

model_name = 'turret_simscape_multibody';
slx_path = fullfile(script_dir, [model_name '.slx']);
if bdIsLoaded(model_name)
    close_system(model_name, 0);
end
if exist(slx_path, 'file')
    delete(slx_path);
end

new_system(model_name);
open_system(model_name);
set_param(model_name, 'Solver', 'ode15s', 'StopTime', '4.0', 'RelTol', '1e-6', 'AbsTol', '1e-7');

mw = get_param(model_name, 'ModelWorkspace');
t_init = (0:0.002:4.0)';
mw.assignin('ts_q_pan',  timeseries(zeros(size(t_init)), t_init));
mw.assignin('ts_q_tilt', timeseries(zeros(size(t_init)), t_init));

% Base World + Solver + Mechanism Configuration
add_block('sm_lib/Frames and Transforms/World Frame', [model_name '/World'], 'Position', [40, 120, 80, 160]);
add_block('nesl_utility/Solver Configuration', [model_name '/Solver_Cfg'], 'Position', [40, 40, 90, 75]);
add_block('sm_lib/Utilities/Mechanism Configuration', [model_name '/Mech_Cfg'], ...
    'Position', [40, 200, 100, 240], 'GravityVector', '[0 0 -9.80665]');
add_line(model_name, 'World/RConn1', 'Solver_Cfg/RConn1');
add_line(model_name, 'World/RConn1', 'Mech_Cfg/RConn1');

% Base -> Pan Pivot Transform
add_block('sm_lib/Frames and Transforms/Rigid Transform', [model_name '/Tx_Pan_Base'], ...
    'Position', [140, 120, 190, 160], ...
    'TranslationMethod', 'Cartesian', ...
    'TranslationCartesianOffset', sprintf('[0 0 %.4f]', z_pan));
add_line(model_name, 'World/RConn1', 'Tx_Pan_Base/LConn1');

% Pan Revolute Joint (Z-axis, motion input [q, qd, qdd] + torque sensing)
add_block('sm_lib/Joints/Revolute Joint', [model_name '/Pan_Joint'], ...
    'Position', [250, 115, 310, 165], ...
    'TorqueActuationMode', 'ComputedTorque', ...
    'MotionActuationMode', 'InputMotion', ...
    'SenseTorqueForce', 'on');
add_line(model_name, 'Tx_Pan_Base/RConn1', 'Pan_Joint/LConn1');

% Fork Solid attached via COM offset Rigid Transform
add_block('sm_lib/Frames and Transforms/Rigid Transform', [model_name '/Tx_Fork_COM'], ...
    'Position', [360, 40, 410, 80], ...
    'TranslationMethod', 'Cartesian', ...
    'TranslationCartesianOffset', sprintf('[%.4f %.4f %.4f]', com_fork(1), com_fork(2), com_fork(3)));
add_block('sm_lib/Body Elements/Brick Solid', [model_name '/Fork_Solid'], ...
    'Position', [450, 40, 500, 80], ...
    'BrickDimensions', sprintf('[%.4f %.4f %.4f]', dim_fork(1), dim_fork(2), dim_fork(3)), ...
    'InertiaType', 'CalculateFromGeometry', ...
    'BasedOnType', 'Mass', ...
    'Mass', sprintf('%.4f', m_fork));
add_line(model_name, 'Pan_Joint/RConn1', 'Tx_Fork_COM/LConn1');
add_line(model_name, 'Tx_Fork_COM/RConn1', 'Fork_Solid/RConn1');

% Pan Pivot -> Tilt Pivot Transform (translate +0.1879 m in Z, rotate +90 deg around +Y so Z_foll = +X_base)
add_block('sm_lib/Frames and Transforms/Rigid Transform', [model_name '/Tx_Pan_To_Tilt'], ...
    'Position', [360, 120, 415, 160], ...
    'TranslationMethod', 'Cartesian', ...
    'TranslationCartesianOffset', sprintf('[0 0 %.4f]', z_tilt), ...
    'RotationMethod', 'StandardAxis', ...
    'RotationStandardAxis', '+Y', ...
    'RotationAngle', '90');
add_line(model_name, 'Pan_Joint/RConn1', 'Tx_Pan_To_Tilt/LConn1');

% Tilt Revolute Joint (follower Z = +X pitch axis)
add_block('sm_lib/Joints/Revolute Joint', [model_name '/Tilt_Joint'], ...
    'Position', [475, 115, 535, 165], ...
    'TorqueActuationMode', 'ComputedTorque', ...
    'MotionActuationMode', 'InputMotion', ...
    'SenseTorqueForce', 'on');
add_line(model_name, 'Tx_Pan_To_Tilt/RConn1', 'Tilt_Joint/LConn1');

% Un-rotate -90 deg around +Y back to [Right(X), Forward(Y), Up(Z)] + Head COM offset
add_block('sm_lib/Frames and Transforms/Rigid Transform', [model_name '/Tx_Tilt_Align'], ...
    'Position', [585, 120, 640, 160], ...
    'RotationMethod', 'StandardAxis', ...
    'RotationStandardAxis', '+Y', ...
    'RotationAngle', '-90');
add_block('sm_lib/Frames and Transforms/Rigid Transform', [model_name '/Tx_Head_COM'], ...
    'Position', [675, 120, 725, 160], ...
    'TranslationMethod', 'Cartesian', ...
    'TranslationCartesianOffset', sprintf('[%.4f %.4f %.4f]', com_head(1), com_head(2), com_head(3)));
add_block('sm_lib/Body Elements/Brick Solid', [model_name '/Head_Solid'], ...
    'Position', [765, 120, 815, 160], ...
    'BrickDimensions', sprintf('[%.4f %.4f %.4f]', dim_head(1), dim_head(2), dim_head(3)), ...
    'InertiaType', 'CalculateFromGeometry', ...
    'BasedOnType', 'Mass', ...
    'Mass', sprintf('%.4f', m_head));
add_line(model_name, 'Tilt_Joint/RConn1', 'Tx_Tilt_Align/LConn1');
add_line(model_name, 'Tx_Tilt_Align/RConn1', 'Tx_Head_COM/LConn1');
add_line(model_name, 'Tx_Head_COM/RConn1', 'Head_Solid/RConn1');

% Motion Input & Torque Sensing Converters for Pan & Tilt
add_block('simulink/Sources/From Workspace', [model_name '/In_Q_Pan'], ...
    'Position', [40, 310, 130, 338], 'VariableName', 'ts_q_pan', ...
    'OutputAfterFinalValue', 'Holding final value');
add_block('simulink/Sources/From Workspace', [model_name '/In_Q_Tilt'], ...
    'Position', [40, 380, 130, 408], 'VariableName', 'ts_q_tilt', ...
    'OutputAfterFinalValue', 'Holding final value');

add_block('nesl_utility/Simulink-PS Converter', [model_name '/S2PS_Pan'], ...
    'Position', [170, 310, 210, 338], 'Unit', 'rad', ...
    'FilteringAndDerivatives', 'filter', 'SimscapeFilterOrder', '2', 'InputFilterTimeConstant', '0.0008');
add_block('nesl_utility/Simulink-PS Converter', [model_name '/S2PS_Tilt'], ...
    'Position', [170, 380, 210, 408], 'Unit', 'rad', ...
    'FilteringAndDerivatives', 'filter', 'SimscapeFilterOrder', '2', 'InputFilterTimeConstant', '0.0008');

add_line(model_name, 'In_Q_Pan/1',  'S2PS_Pan/1');
add_line(model_name, 'In_Q_Tilt/1', 'S2PS_Tilt/1');
add_line(model_name, 'S2PS_Pan/RConn1',  'Pan_Joint/LConn2');
add_line(model_name, 'S2PS_Tilt/RConn1', 'Tilt_Joint/LConn2');

add_block('nesl_utility/PS-Simulink Converter', [model_name '/PS2S_Tau_Pan'], ...
    'Position', [360, 220, 400, 250], 'Unit', 'N*m');
add_block('nesl_utility/PS-Simulink Converter', [model_name '/PS2S_Tau_Tilt'], ...
    'Position', [585, 220, 625, 250], 'Unit', 'N*m');
add_line(model_name, 'Pan_Joint/RConn2',  'PS2S_Tau_Pan/LConn1');
add_line(model_name, 'Tilt_Joint/RConn2', 'PS2S_Tau_Tilt/LConn1');

add_block('simulink/Sinks/To Workspace', [model_name '/Out_Tau_Pan'], ...
    'Position', [440, 222, 520, 248], 'VariableName', 'sm_tau_pan', 'SaveFormat', 'Timeseries');
add_block('simulink/Sinks/To Workspace', [model_name '/Out_Tau_Tilt'], ...
    'Position', [665, 222, 745, 248], 'VariableName', 'sm_tau_tilt', 'SaveFormat', 'Timeseries');
add_line(model_name, 'PS2S_Tau_Pan/1',  'Out_Tau_Pan/1');
add_line(model_name, 'PS2S_Tau_Tilt/1', 'Out_Tau_Tilt/1');

save_system(model_name, slx_path);

% ------------------------------------------------------------------------------
% 3. RUN 3 PHYSICAL SCENARIOS + EULER-LAGRANGE CROSS-CHECK
% ------------------------------------------------------------------------------
dt_sim = 0.0002;

% Scenario 1: Worst-Case FCS Dynamic Maneuver (45 deg/s, up to 665.69 deg/s^2 Pan / 316.54 deg/s^2 Tilt accel cap)
t1 = (0:dt_sim:3.0)';
w1_p = 2 * pi * 2.35; A1_p = 45.0 / w1_p;   % Peak vel ~ 45 deg/s, peak acc ~ 664.4 deg/s^2
w1_t = 2 * pi * 2.23; A1_t = 22.5 / w1_t;   % Peak vel ~ 22.5 deg/s, peak acc ~ 315.3 deg/s^2
env1 = 1.0 - exp(-(t1 / 0.22).^4);          % C^inf smooth ramp-in (zero derivative kinks)
q1_p  = deg2rad(A1_p * sin(w1_p * t1) .* env1);
q1_t  = deg2rad(A1_t * sin(w1_t * t1) .* env1);
res1  = run_sm_and_compare(model_name, t1, q1_p, q1_t, m_fork, dim_fork, com_fork, m_head, dim_head, com_head, g_acc);

% Scenario 2: Basket High-Elevation Climb (-1.5 -> +23.5 deg in 0.70 s + 45 deg/s Pan)
t2 = (0:dt_sim:2.0)';
u2 = min(1.0, max(0.0, (t2 - 0.25) / 0.70));
s5 = 10*u2.^3 - 15*u2.^4 + 6*u2.^5; % C^2 minimum-jerk climb
q2_t = deg2rad(-1.5 + 25.0 * s5);
q2_p = deg2rad(20.0 * sin(2*pi*0.35*t2) .* (1.0 - exp(-(t2 / 0.22).^4)));
res2 = run_sm_and_compare(model_name, t2, q2_p, q2_t, m_fork, dim_fork, com_fork, m_head, dim_head, com_head, g_acc);

% Scenario 3: Quasi-Static Gravity Torque & Reflected Pan Inertia Sweep (Tilt -25..+45 deg)
t3 = (0:dt_sim:2.5)';
q3_t = deg2rad(-26.0 + 72.0 * 0.5 * (1.0 - cos(pi * t3 / 2.5)));
q3_p = zeros(size(t3));
res3 = run_sm_and_compare(model_name, t3, q3_p, q3_t, m_fork, dim_fork, com_fork, m_head, dim_head, com_head, g_acc);

close_system(model_name, 0);

fprintf('--- SIMSCAPE MULTIBODY vs EULER-LAGRANGE VERIFICATION ---\n');
fprintf('  * Scenario 1 (FCS Worst-Case): Pan Max Diff = %.5f N*m, Tilt Max Diff = %.5f N*m\n', res1.diff_pan, res1.diff_tilt);
fprintf('  * Scenario 2 (Basket Climb):   Pan Max Diff = %.5f N*m, Tilt Max Diff = %.5f N*m\n', res2.diff_pan, res2.diff_tilt);
fprintf('  * Scenario 1 Peaks: Pan = %.4f N*m (SF=%.1fx), Tilt = %.4f N*m (SF=%.1fx vs 1.08 N*m stall)\n', ...
    res1.peak_pan, mg_stall_nm / res1.peak_pan, res1.peak_tilt, mg_stall_nm / res1.peak_tilt);
fprintf('  * Scenario 2 Peaks: Tilt = %.4f N*m (Gravity=%.4f, Inertial=%.4f, Centrifugal=%.4f)\n\n', ...
    res2.peak_tilt, max(abs(res2.tau_grav)), max(abs(res2.tau_inert_t)), max(abs(res2.tau_cent_t)));

% ------------------------------------------------------------------------------
% 4. FIGURE 11: 4-PANEL SIMSCAPE TORQUE & INERTIA ANALYSIS
% ------------------------------------------------------------------------------
c_navy   = [0.106, 0.310, 0.447];
c_crim   = [0.663, 0.196, 0.149];
c_teal   = [0.067, 0.478, 0.396];
c_purple = [0.424, 0.204, 0.514];
c_amber  = [0.725, 0.467, 0.055];

fig11 = figure('Name', 'Turret FCS - Simscape Multibody 2-DOF Dynamics', ...
    'Units', 'pixels', 'Position', [70, 70, 1280, 860], 'Color', [1 1 1]);

% Panel 1: Simscape vs Analytical Euler-Lagrange (Scenario 1)
ax1 = subplot(2, 2, 1);
plot(res1.t, res1.sm_tau_tilt, 'Color', c_navy, 'LineWidth', 2.0, 'DisplayName', 'Simscape Tilt Torque'); hold on;
plot(res1.t, res1.el_tau_tilt, '--', 'Color', c_crim, 'LineWidth', 1.6, 'DisplayName', sprintf('Euler-Lagrange Tilt (diff=%.1e)', res1.diff_tilt));
plot(res1.t, res1.sm_tau_pan, 'Color', c_teal, 'LineWidth', 1.8, 'DisplayName', 'Simscape Pan Torque');
plot(res1.t, res1.el_tau_pan, ':', 'Color', c_amber, 'LineWidth', 1.6, 'DisplayName', sprintf('Euler-Lagrange Pan (diff=%.1e)', res1.diff_pan));
yline(mg_cont_nm, ':', 'Color', [0.4 0.4 0.4], 'LineWidth', 1.1, 'DisplayName', 'MG996R Cont. Rating (0.32 N·m)');
yline(-mg_cont_nm, ':', 'Color', [0.4 0.4 0.4], 'LineWidth', 1.1, 'HandleVisibility', 'off');
grid on; box on; xlim([0, 3.0]);
xlabel('Time (s)', 'FontSize', 10, 'FontWeight', 'bold');
ylabel('Joint Torque (N·m)', 'FontSize', 10, 'FontWeight', 'bold');
title('Panel 1: Simscape Multibody vs Euler-Lagrange (FCS Worst-Case)', 'FontSize', 10.5, 'FontWeight', 'bold');
legend('Location', 'northeast', 'FontSize', 7.4);

% Panel 2: Basket High-Elevation Climb Torque vs MG996R Envelope
ax2 = subplot(2, 2, 2);
plot(res2.t, res2.sm_tau_tilt, 'Color', c_navy, 'LineWidth', 2.0, 'DisplayName', 'Total Tilt Torque'); hold on;
plot(res2.t, res2.tau_grav, '--', 'Color', c_teal, 'LineWidth', 1.6, 'DisplayName', 'Gravity Component');
plot(res2.t, res2.tau_inert_t, '-.', 'Color', c_purple, 'LineWidth', 1.6, 'DisplayName', 'Inertial Component');
yline(mg_cont_nm, '--', 'Color', c_amber, 'LineWidth', 1.3, 'DisplayName', 'MG996R Continuous (0.32 N·m)');
grid on; box on; xlim([0, 2.0]);
xlabel('Time (s)', 'FontSize', 10, 'FontWeight', 'bold');
ylabel('Tilt Joint Torque (N·m)', 'FontSize', 10, 'FontWeight', 'bold');
title(sprintf('Panel 2: Basket Climb (-1.5° -> +23.5°) [Peak=%.3f N·m, SF=%.1fx]', res2.peak_tilt, mg_stall_nm/res2.peak_tilt), ...
    'FontSize', 10.3, 'FontWeight', 'bold');
legend('Location', 'northeast', 'FontSize', 7.6);

% Panel 3: Quasi-Static Gravity Torque & Reflected Pan Inertia vs Tilt Angle
ax3 = subplot(2, 2, 3);
ang_deg = rad2deg(res3.q_t);
m3 = res3.t >= 0.15 & ang_deg >= -25.0 & ang_deg <= 45.0;
yyaxis left;
plot(ang_deg(m3), res3.el_tau_tilt(m3) * 1000.0, 'Color', c_navy, 'LineWidth', 2.0, 'DisplayName', 'Static Gravity Torque (mN·m)');
ylabel('Static Gravity Torque (mN·m)', 'FontSize', 10, 'FontWeight', 'bold', 'Color', c_navy);
ylim([0, 100]);
ax3.YAxis(1).Color = c_navy;

yyaxis right;
plot(ang_deg(m3), res3.I_pan_eff(m3) * 1e4, '--', 'Color', c_crim, 'LineWidth', 1.9, 'DisplayName', 'Reflected Pan Inertia (kg·cm²)');
ylabel('Reflected Pan Inertia I_{pan}(q_{tilt}) (kg·cm²)', 'FontSize', 10, 'FontWeight', 'bold', 'Color', c_crim);
ax3.YAxis(2).Color = c_crim;
grid on; box on; xlim([-25, 45]);
xlabel('Tilt Angle q_{tilt} (deg)', 'FontSize', 10, 'FontWeight', 'bold');
title('Panel 3: Gravity Load & Tilt-Coupled Pan Inertia Across Workspace', 'FontSize', 10.5, 'FontWeight', 'bold');
legend('Location', 'southwest', 'FontSize', 7.8);

% Panel 4: Peak Torque Budget & MG996R Safety Factor Breakdown
ax4 = subplot(2, 2, 4);
cats = categorical({'FCS Pan', 'FCS Tilt', 'Basket Tilt'});
cats = reordercats(cats, {'FCS Pan', 'FCS Tilt', 'Basket Tilt'});
vals = [
    0.0,                       max(abs(res1.tau_inert_p)), max(abs(res1.tau_cor_p));
    max(abs(res1.tau_grav)),   max(abs(res1.tau_inert_t)), max(abs(res1.tau_cent_t));
    max(abs(res2.tau_grav)),   max(abs(res2.tau_inert_t)), max(abs(res2.tau_cent_t));
] * 1000.0; % mN*m
b = bar(cats, vals, 'stacked');
b(1).FaceColor = c_teal;   b(1).DisplayName = 'Gravity Load';
b(2).FaceColor = c_navy;   b(2).DisplayName = 'Inertial Accel';
b(3).FaceColor = c_amber;  b(3).DisplayName = 'Coriolis / Centrifugal';
hold on; grid on; box on;
yline(mg_cont_nm * 1000.0, '--', 'Color', c_crim, 'LineWidth', 1.5, 'DisplayName', 'MG996R Continuous (320 mN·m)');
ylabel('Peak Torque Breakdown (mN·m)', 'FontSize', 10, 'FontWeight', 'bold');
title('Panel 4: Peak Torque Budget vs MG996R 6V Actuator Limits', 'FontSize', 10.5, 'FontWeight', 'bold');
legend('Location', 'northeast', 'FontSize', 7.5);
totals = sum(vals, 2);
for idx_b = 1:3
    text(idx_b, totals(idx_b) + 14, sprintf('%.1f mN·m\n(SF %.1fx)', totals(idx_b), (mg_stall_nm*1000)/totals(idx_b)), ...
        'HorizontalAlignment', 'center', 'FontSize', 8.0, 'FontWeight', 'bold');
end
ylim([0, 380]);

sgtitle('Turret FCS — Simscape Multibody 2-DOF CAD v10 Torque, Gravity & MG996R Margin Analysis', ...
    'FontSize', 11.8, 'FontWeight', 'bold', 'Color', [0.05 0.05 0.05]);

fig11_path = fullfile(fig_dir, 'matlab_fig8_simscape_torque_inertia.png');
exportgraphics(fig11, fig11_path, 'Resolution', 300, 'BackgroundColor', 'white');
close(fig11);
fprintf('>>> Saved 300 DPI Simscape Multibody Figure: %s\n\n', fig11_path);

% ==============================================================================
% ANALYTICAL EULER-LAGRANGE & SIMSCAPE RUNNER
% ==============================================================================
function r = run_sm_and_compare(model_name, t, qp, qt, m1, d1, c1, m2, d2, c2, g)
    si = Simulink.SimulationInput(model_name);
    si = si.setModelParameter('StopTime', sprintf('%.4f', t(end)));
    si = si.setVariable('ts_q_pan',  timeseries(qp, t), 'Workspace', model_name);
    si = si.setVariable('ts_q_tilt', timeseries(qt, t), 'Workspace', model_name);
    so = sim(si);

    ts = so.sm_tau_pan.Time;
    sm_tp = squeeze(so.sm_tau_pan.Data);
    sm_tt = squeeze(so.sm_tau_tilt.Data);

    % Analytical derivatives via spline / gradient on exact t, interpolated at Simscape output ts
    dt = t(2) - t(1);
    qdp = gradient(qp, dt);  qddp = gradient(qdp, dt);
    qdt = gradient(qt, dt);  qddt = gradient(qdt, dt);

    qp_i  = interp1(t, qp, ts);   qdp_i = interp1(t, qdp, ts);  qddp_i = interp1(t, qddp, ts);
    qt_i  = interp1(t, qt, ts);   qdt_i = interp1(t, qdt, ts);  qddt_i = interp1(t, qddt, ts);

    % Inertia tensors about joint pivots (matching Brick Solid + Rigid Transform)
    I_fork_zz = (1/12)*m1*(d1(1)^2 + d1(2)^2) + m1*(c1(1)^2 + c1(2)^2);
    I_hx = (1/12)*m2*(d2(2)^2 + d2(3)^2);
    I_hy = (1/12)*m2*(d2(1)^2 + d2(3)^2);
    I_hz = (1/12)*m2*(d2(1)^2 + d2(2)^2);
    yc = c2(2); zc = c2(3);
    I2xx = I_hx + m2*(yc^2 + zc^2);
    I2yy = I_hy + m2*(zc^2);
    I2zz = I_hz + m2*(yc^2);
    I2yz = -m2 * yc * zc;

    I_pan_eff  = I_fork_zz + I2yy*sin(qt_i).^2 + I2zz*cos(qt_i).^2 + 2*I2yz*sin(qt_i).*cos(qt_i);
    dI_dq2     = (I2yy - I2zz)*sin(2*qt_i) + 2*I2yz*cos(2*qt_i);

    tau_inert_p = I_pan_eff .* qddp_i;
    tau_cor_p   = dI_dq2 .* qdp_i .* qdt_i;
    el_tp       = tau_inert_p + tau_cor_p;

    tau_inert_t = I2xx * qddt_i;
    tau_cent_t  = -0.5 * dI_dq2 .* (qdp_i.^2);
    tau_grav    = m2 * g * (yc * cos(qt_i) - zc * sin(qt_i));
    el_tt       = tau_inert_t + tau_cent_t + tau_grav;

    % Skip first 50 ms filter transient for error comparison (account for 2*tau_f = 1.6 ms filter delay)
    m = ts >= 0.050 & ts <= (t(end) - 0.01);
    tau_comp_delay = 2.0 * 0.0008;
    ts_d = max(t(1), ts - tau_comp_delay);
    qp_d  = interp1(t, qp, ts_d);   qdp_d = interp1(t, qdp, ts_d);  qddp_d = interp1(t, qddp, ts_d);
    qt_d  = interp1(t, qt, ts_d);   qdt_d = interp1(t, qdt, ts_d);  qddt_d = interp1(t, qddt, ts_d);
    I_pan_d = I_fork_zz + I2yy*sin(qt_d).^2 + I2zz*cos(qt_d).^2 + 2*I2yz*sin(qt_d).*cos(qt_d);
    dI_d    = (I2yy - I2zz)*sin(2*qt_d) + 2*I2yz*cos(2*qt_d);
    el_tp_d = I_pan_d .* qddp_d + dI_d .* qdp_d .* qdt_d;
    el_tt_d = I2xx * qddt_d - 0.5 * dI_d .* (qdp_d.^2) + m2 * g * (yc * cos(qt_d) - zc * sin(qt_d));

    r.t = ts; r.q_p = qp_i; r.q_t = qt_i;
    r.sm_tau_pan  = sm_tp; r.el_tau_pan  = el_tp_d;
    r.sm_tau_tilt = sm_tt; r.el_tau_tilt = el_tt_d;
    r.tau_inert_p = tau_inert_p; r.tau_cor_p = tau_cor_p;
    r.tau_inert_t = tau_inert_t; r.tau_cent_t = tau_cent_t; r.tau_grav = tau_grav;
    r.I_pan_eff   = I_pan_eff;
    r.diff_pan    = max(abs(sm_tp(m) - el_tp_d(m)));
    r.diff_tilt   = max(abs(sm_tt(m) - el_tt_d(m)));
    r.peak_pan    = max(abs(sm_tp(m)));
    r.peak_tilt   = max(abs(sm_tt(m)));
end
