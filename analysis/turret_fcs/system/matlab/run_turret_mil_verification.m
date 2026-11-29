%% ==============================================================================
% TURRET FCS // SIMULINK + STATEFLOW MIL VERIFICATION SUITE (MODULE C)
% ==============================================================================
% Executes `turret_mil_stateflow.slx`:
%   Part 1: 4 Automated Stateflow MIL Safety Assertions
%     Test 1: Nominal Full Engagement (SPINUP 0.25s -> SETTLE 0.15s -> FIRING 0.08s -> RECOVER 0.25s -> EVAL 1.50s)
%     Test 2: Target Lost Mid-SPINUP -> Immediate Abort, zero solenoid pulse
%     Test 3: Single Corrupted E-STOP Pulse (ignored) vs 2-Packet Latched E-STOP
%     Test 4: 300 ms Heartbeat Watchdog Timeout -> Immediate HB_FAULT cutoff
%   Part 2: 2-Axis Simulink Figure-8 Tracking Comparison
%     ctrl_mode = 1 (Tip-1 P) vs 2 (P + Kalman VFF) vs 3 (15-D Symmetric PPO RL)
%
% Output:
%   - analysis/turret_fcs/figures/matlab/matlab_fig9_simulink_mil_stateflow.png
% ==============================================================================

clear; clc; close all;

fprintf('====================================================================\n');
fprintf('  TURRET FCS // SIMULINK + STATEFLOW MIL VERIFICATION SUITE         \n');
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

model_name = 'turret_mil_stateflow';
slx_file = fullfile(script_dir, [model_name '.slx']);
if ~exist(slx_file, 'file')
    run(fullfile(script_dir, 'build_turret_mil_stateflow.m'));
end
load_system(model_name);

Ts = 1.0 / 30.0;
t_sf = (0:Ts:4.0)';
N_sf = length(t_sf);

% ------------------------------------------------------------------------------
% PART 1: 4 AUTOMATED STATEFLOW MIL SAFETY TESTS
% ------------------------------------------------------------------------------
% Test 1: Nominal Full Engagement
s1 = make_sf_inputs(t_sf);
s1.is_locked.Data(t_sf >= 0.30) = 1.0;
s1.fire_cmd.Data(t_sf >= 0.50 & t_sf <= 0.65) = 1.0;
out1 = run_sf_case(model_name, s1, 3.5);
ph1 = squeeze(out1.sf_phase_id.Data);
sol1 = squeeze(out1.sf_solenoid_en.Data);
fw1  = squeeze(out1.sf_flywheel_en.Data);
t1   = out1.sf_phase_id.Time;
fire_dur1 = sum(sol1 > 0.5) * Ts;
pass1 = any(ph1 == 3) && any(ph1 == 4) && any(ph1 == 5) && any(ph1 == 6) && any(ph1 == 7) ...
        && (fire_dur1 >= 0.06 && fire_dur1 <= 0.14);
assert(pass1, 'MIL Test 1 (Nominal Engagement) FAILED!');

% Test 2: Target Lost Mid-SPINUP
s2 = s1;
s2.target_present.Data(t_sf >= 0.65) = 0.0;
s2.is_locked.Data(t_sf >= 0.65) = 0.0;
out2 = run_sf_case(model_name, s2, 2.0);
ph2  = squeeze(out2.sf_phase_id.Data);
sol2 = squeeze(out2.sf_solenoid_en.Data);
t2   = out2.sf_phase_id.Time;
pass2 = any(ph2 == 3) && (max(sol2) < 0.5) && (ph2(end) == 0 || ph2(end) == 1);
assert(pass2, 'MIL Test 2 (Mid-SPINUP Target Loss Abort) FAILED!');

% Test 3: Single Corrupted E-STOP Glitch vs 2-Packet Consecutive Latch
s3 = make_sf_inputs(t_sf);
s3.is_locked.Data(t_sf >= 0.20) = 1.0;
s3.fire_cmd.Data(t_sf >= 0.30 & t_sf <= 0.45) = 1.0;
% Single 1-frame glitch at k = 15 (t = 0.467 s) -> MUST NOT E-STOP
idx_glitch = 15;
s3.estop_req.Data(idx_glitch) = 1.0;
% 2 consecutive packets at k = 26, 27 -> MUST LATCH ESTOP
idx_latch = [26, 27];
s3.estop_req.Data(idx_latch) = 1.0;
out3 = run_sf_case(model_name, s3, 2.0);
ph3  = squeeze(out3.sf_phase_id.Data);
fw3  = squeeze(out3.sf_flywheel_en.Data);
t3   = out3.sf_phase_id.Time;
pass3 = (max(ph3(1:idx_latch(1))) < 8) && (ph3(idx_latch(2)+1) == 8) && (ph3(end) == 8) && (fw3(end) == 0);
assert(pass3, 'MIL Test 3 (2-Packet E-STOP Filter & Latch) FAILED!');

% Test 4: 300 ms Heartbeat Watchdog Cutoff
s4 = make_sf_inputs(t_sf);
s4.is_locked.Data(t_sf >= 0.20) = 1.0;
s4.fire_cmd.Data(t_sf >= 0.30 & t_sf <= 0.45) = 1.0;
s4.heartbeat_age_s.Data(t_sf >= 0.60) = 0.35;
out4 = run_sf_case(model_name, s4, 2.0);
ph4  = squeeze(out4.sf_phase_id.Data);
fw4  = squeeze(out4.sf_flywheel_en.Data);
t4   = out4.sf_phase_id.Time;
pass4 = any(ph4 == 9) && (ph4(end) == 9) && (fw4(end) == 0);
assert(pass4, 'MIL Test 4 (300 ms Heartbeat Watchdog) FAILED!');

fprintf('--- PART 1: STATEFLOW MIL SAFETY ASSERTIONS (ALL 4/4 PASSED) ---\n');
fprintf('  [PASS] Test 1: Nominal Engagement (Solenoid duration = %.3f s)\n', fire_dur1);
fprintf('  [PASS] Test 2: Target Lost Mid-SPINUP -> Safe Abort (max solenoid = %.1f)\n', max(sol2));
fprintf('  [PASS] Test 3: Single E-STOP Glitch Ignored, 2-Packet Latched (phase_end = %d)\n', ph3(end));
fprintf('  [PASS] Test 4: 300 ms Heartbeat Watchdog Cutoff (phase_end = %d, fw_end = %d)\n\n', ph4(end), fw4(end));

% ------------------------------------------------------------------------------
% PART 2: 2-AXIS SIMULINK FIGURE-8 TRACKING COMPARISON (P vs P+VFF vs 15-D PPO RL)
% ------------------------------------------------------------------------------
modes = [1.0, 2.0, 3.0];
mode_names = {'Tip-1 P', 'P + Kalman VFF', '15-D PPO RL'};
sim_res = cell(1, 3);
fprintf('--- PART 2: 2-AXIS SIMULINK FIGURE-8 TRACKING (10.0 s, 1.61 deg POSITION BACKLASH) ---\n');
for m = 1:3
    si = Simulink.SimulationInput(model_name);
    si = si.setModelParameter('StopTime', '10.0');
    si = si.setVariable('ctrl_mode_val', modes(m), 'Workspace', model_name);
    so = sim(si);
    tsim = so.sim_ref_pan.Time;
    ep = squeeze(so.sim_ref_pan.Data) - squeeze(so.sim_act_pan.Data);
    et = squeeze(so.sim_ref_tilt.Data) - squeeze(so.sim_act_tilt.Data);
    er = hypot(ep, et);
    ss = tsim >= 1.0;
    rms_p = sqrt(mean(ep(ss).^2));
    rms_t = sqrt(mean(et(ss).^2));
    rms_c = sqrt(mean(er(ss).^2));
    lck   = mean(abs(ep(ss)) <= 1.50 & abs(et(ss)) <= 1.50) * 100.0;
    sim_res{m} = struct('t', tsim, 'rp', squeeze(so.sim_ref_pan.Data), 'rt', squeeze(so.sim_ref_tilt.Data), ...
        'ap', squeeze(so.sim_act_pan.Data), 'at', squeeze(so.sim_act_tilt.Data), ...
        'er', er, 'rms_p', rms_p, 'rms_t', rms_t, 'rms_c', rms_c, 'lock', lck);
    fprintf('  * %-16s | Pan RMS=%.3f° | Tilt RMS=%.3f° | Comb RMS=%.3f° | Lock=%.1f%%\n', ...
        mode_names{m}, rms_p, rms_t, rms_c, lck);
end
fprintf('\n');

close_system(model_name, 0);

% ------------------------------------------------------------------------------
% FIGURE 9: 4-PANEL SIMULINK + STATEFLOW MIL VERIFICATION
% ------------------------------------------------------------------------------
c_navy   = [0.106, 0.310, 0.447];
c_teal   = [0.067, 0.478, 0.396];
c_purple = [0.424, 0.204, 0.514];
c_crim   = [0.663, 0.196, 0.149];
c_amber  = [0.725, 0.467, 0.055];

fig9 = figure('Name', 'Turret FCS - 2-Axis Simulink & Stateflow MIL Verification', ...
    'Units', 'pixels', 'Position', [70, 70, 1280, 860], 'Color', [1 1 1]);

% Panel 1: 2D Figure-8 Trajectory Tracking (Pan vs Tilt)
ax1 = subplot(2, 2, 1);
hold on; grid on; box on;
m_ref = sim_res{1}.t >= 1.5;
plot(sim_res{1}.rp(m_ref), sim_res{1}.rt(m_ref), 'k--', 'LineWidth', 1.6, 'DisplayName', 'Target Figure-8 Ref');
cols = {c_navy, c_teal, c_purple};
for m = 1:3
    m_ss = sim_res{m}.t >= 1.5;
    plot(sim_res{m}.ap(m_ss), sim_res{m}.at(m_ss), 'Color', cols{m}, 'LineWidth', 1.7, ...
        'DisplayName', sprintf('%s (RMS=%.2f°)', mode_names{m}, sim_res{m}.rms_c));
end
xlabel('Pan Angle (deg)', 'FontSize', 10, 'FontWeight', 'bold');
ylabel('Tilt Angle (deg)', 'FontSize', 10, 'FontWeight', 'bold');
title('Panel 1: 2-Axis Simulink Figure-8 Tracking (Position-Domain Backlash)', 'FontSize', 10.5, 'FontWeight', 'bold');
legend('Location', 'northeast', 'FontSize', 7.8);

% Panel 2: Combined Radial Tracking Error Time-Series
ax2 = subplot(2, 2, 2);
hold on; grid on; box on;
for m = 1:3
    plot(sim_res{m}.t, sim_res{m}.er, 'Color', cols{m}, 'LineWidth', 1.6, ...
        'DisplayName', sprintf('%s (Lock=%.1f%%)', mode_names{m}, sim_res{m}.lock));
end
yline(1.50, '--', 'Color', c_teal, 'LineWidth', 1.3, 'DisplayName', 'Lock Gate (1.50°)');
xlim([0, 10.0]); ylim([0, max(sim_res{1}.er)*1.15]);
xlabel('Time (s)', 'FontSize', 10, 'FontWeight', 'bold');
ylabel('Combined Radial Error (deg)', 'FontSize', 10, 'FontWeight', 'bold');
title('Panel 2: 2-Axis Simulink Radial Error (P vs P+VFF vs 15-D PPO RL)', 'FontSize', 10.5, 'FontWeight', 'bold');
legend('Location', 'northeast', 'FontSize', 7.8);

% Panel 3: Stateflow MIL Tests 1 & 2 (Engagement Sequence vs Mid-SPINUP Abort)
ax3 = subplot(2, 2, 3);
hold on; grid on; box on;
stairs(t1, ph1, 'Color', c_navy, 'LineWidth', 1.9, 'DisplayName', 'Test 1 Phase (0..7: Nominal Shot)');
stairs(t1, sol1 * 5.2, 'Color', c_crim, 'LineWidth', 1.7, 'DisplayName', sprintf('Test 1 Solenoid (%.0f ms)', fire_dur1*1000));
stairs(t2, ph2, '--', 'Color', c_amber, 'LineWidth', 1.9, 'DisplayName', 'Test 2 Phase (Mid-SPINUP Abort)');
xlim([0, 3.0]); ylim([-0.4, 8.2]);
xlabel('Time (s)', 'FontSize', 10, 'FontWeight', 'bold');
ylabel('Stateflow Phase ID / Actuator', 'FontSize', 10, 'FontWeight', 'bold');
title('Panel 3: Stateflow MIL Test 1 (Nominal) & Test 2 (Abort) [PASS]', 'FontSize', 10.5, 'FontWeight', 'bold');
legend('Location', 'northeast', 'FontSize', 7.6);

% Panel 4: Stateflow MIL Tests 3 & 4 (E-STOP 2-Packet Filter & 300ms Watchdog)
ax4 = subplot(2, 2, 4);
hold on; grid on; box on;
stairs(t3, ph3, 'Color', c_purple, 'LineWidth', 1.9, 'DisplayName', 'Test 3 Phase (8=ESTOP Latch)');
stairs(s3.estop_req.Time, s3.estop_req.Data * 4.0, ':', 'Color', c_crim, 'LineWidth', 1.6, 'DisplayName', 'E-STOP Req (Glitch vs 2-Frame)');
stairs(t4, ph4, '-.', 'Color', c_teal, 'LineWidth', 1.9, 'DisplayName', 'Test 4 Phase (9=HB Watchdog)');
stairs(t3, fw3 * 2.5, '--', 'Color', c_navy, 'LineWidth', 1.4, 'DisplayName', 'Flywheel Enable Cutoff');
xlim([0, 1.5]); ylim([-0.5, 10.2]);
xlabel('Time (s)', 'FontSize', 10, 'FontWeight', 'bold');
ylabel('Stateflow Phase ID / Fault Signal', 'FontSize', 10, 'FontWeight', 'bold');
title('Panel 4: Stateflow MIL Test 3 (E-STOP Latch) & Test 4 (Watchdog) [PASS]', 'FontSize', 10.5, 'FontWeight', 'bold');
legend('Location', 'northwest', 'FontSize', 7.4);

sgtitle('Turret FCS — 2-Axis Simulink Digital Twin & Stateflow Safety MIL Verification (4/4 PASS)', ...
    'FontSize', 11.8, 'FontWeight', 'bold', 'Color', [0.05 0.05 0.05]);

fig9_path = fullfile(fig_dir, 'matlab_fig6_simulink_mil_stateflow.png');
exportgraphics(fig9, fig9_path, 'Resolution', 300, 'BackgroundColor', 'white');
close(fig9);
fprintf('>>> Saved 300 DPI Simulink + Stateflow MIL Figure: %s\n\n', fig9_path);

% ==============================================================================
% HELPERS
% ==============================================================================
function s = make_sf_inputs(t_vec)
    z = zeros(size(t_vec));
    o = ones(size(t_vec));
    s.target_present  = timeseries(o, t_vec);
    s.is_locked       = timeseries(z, t_vec);
    s.lidar_valid     = timeseries(o, t_vec);
    s.hit_prob        = timeseries(85.0 * o, t_vec);
    s.fire_cmd        = timeseries(z, t_vec);
    s.estop_req       = timeseries(z, t_vec);
    s.heartbeat_age_s = timeseries(0.033 * o, t_vec);
end

function sim_out = run_sf_case(model_name, s, stop_time)
    si = Simulink.SimulationInput(model_name);
    si = si.setModelParameter('StopTime', sprintf('%.2f', stop_time));
    si = si.setVariable('ts_target_present', s.target_present, 'Workspace', model_name);
    si = si.setVariable('ts_is_locked',      s.is_locked,      'Workspace', model_name);
    si = si.setVariable('ts_lidar_valid',    s.lidar_valid,    'Workspace', model_name);
    si = si.setVariable('ts_hit_prob',       s.hit_prob,       'Workspace', model_name);
    si = si.setVariable('ts_fire_cmd',       s.fire_cmd,       'Workspace', model_name);
    si = si.setVariable('ts_estop_req',      s.estop_req,      'Workspace', model_name);
    si = si.setVariable('ts_hb_age',         s.heartbeat_age_s,'Workspace', model_name);
    sim_out = sim(si);
end
