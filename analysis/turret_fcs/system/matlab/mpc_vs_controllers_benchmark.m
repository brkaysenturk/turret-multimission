%% ==============================================================================
% TURRET FCS // CONSTRAINED LINEAR MPC & CLASSICAL SMITH PREDICTOR BENCHMARK
% ==============================================================================
% Module D:
%   Quantitative side-by-side benchmark of 5 controllers on the IDENTICAL
%   nonlinear 2-axis turret plant (tau = 30 ms, 90 ms delay, 1.61 deg centered
%   backlash, 0.10 deg quantization + residue, 3.5 px YOLO noise):
%     1) Production Tip-1 P (v4.2 Optuna Trial #145)
%     2) Tip-1 P + Kalman Velocity Feedforward (v4.2 Optuna Trial #65)
%     3) Classical Smith Predictor (delay-free internal model + P)
%     4) Constrained Linear MPC (MPC Toolbox: H_p=15, H_c=4, MV & rate bounds)
%     5) 15-D Symmetric PPO RL (rl_v2_1_policy.mat, Klein Z2xZ2 symmetry)
%
% Scenarios:
%   - P0 (Static Lock, 5 s): 6 deg pan / 3 deg tilt initial step
%   - P7 (2D Figure-8, 10 s): Pan 12 deg @ 0.18 Hz, Tilt 6 deg @ 0.36 Hz
%   - P5 (Abrupt Zigzag, 8 s): Sharp triangular direction reversals
%
% Output:
%   - analysis/turret_fcs/figures/matlab/matlab_fig7_mpc_benchmark.png
% ==============================================================================

clear; clc; close all;

fprintf('====================================================================\n');
fprintf('  TURRET FCS // MPC vs SMITH vs P vs P+VFF vs 15-D PPO RL BENCHMARK \n');
fprintf('====================================================================\n\n');

ssot = load_ssot_params();
script_dir = ssot.script_dir;
project_root = ssot.project_root;
fig_dir = ssot.fig_dir;

% Load 15-D PPO policy weights
rl_mat = fullfile(script_dir, 'rl_v2_1_policy.mat');
if ~exist(rl_mat, 'file')
    error('Missing rl_v2_1_policy.mat! Run Step 0 export first.');
end
policy = load(rl_mat);

% ------------------------------------------------------------------------------
% 1. SSOT PARAMETERS & MPC TOOLBOX DESIGN (ssot_params.json)
% ------------------------------------------------------------------------------
Ts = ssot.plant.ts_s;
cfg = struct();
cfg.Ts = Ts;
cfg.K = ssot.plant.k_nom;
cfg.tau = ssot.plant.tau_s;
cfg.delay_frames = ssot.plant.delay_frames;
cfg.backlash_deg = ssot.fcs.actuator.backlash_deg;
cfg.quant_deg = ssot.fcs.actuator.servo_deadband_deg;
cfg.fx = ssot.fcs.optics.fx;
cfg.fy = ssot.fcs.optics.fy;
cfg.noise_px = ssot.fcs.rl.yolo_noise_std;

% Production P & VFF (ssot_params.json <- turret_fcs/config.py)
cfg.kp_pan = ssot.fcs.control.kp_pan;
cfg.kp_tilt = ssot.fcs.control.kp_tilt;
cfg.db_pan = ssot.fcs.control.deadband_pan_deg;
cfg.db_tilt = ssot.fcs.control.deadband_tilt_deg;
cfg.alpha_ema = ssot.fcs.control.alpha_filter;
cfg.accel_pan = ssot.fcs.control.cmd_accel_pan_deg_s2;
cfg.accel_tilt = ssot.fcs.control.cmd_accel_tilt_deg_s2;
cfg.in_flight_damping = ssot.fcs.control.in_flight_damping;
cfg.max_step_pan = ssot.fcs.actuator.max_step_pan_deg;
cfg.max_step_tilt = ssot.fcs.actuator.max_step_tilt_deg;
cfg.lock_gate = ssot.fcs.lock.gate_slow_deg;

% VFF & Kalman (ssot_params.json)
cfg.vff_gain = ssot.fcs.control.vff_gain;
cfg.vff_db_low = ssot.fcs.control.vff_deadband_low_deg_s;
cfg.vff_db_high = ssot.fcs.control.vff_deadband_high_deg_s;
cfg.vff_max_pan = ssot.fcs.control.max_vff_speed_deg_s;
cfg.vff_max_tilt = ssot.plant.max_tilt_vff_speed_deg_s;
cfg.kalman_r = ssot.fcs.kalman.r_var;
cfg.kalman_sigma_a = ssot.fcs.kalman.sigma_a;
cfg.kalman_db_low = ssot.fcs.kalman.velocity_deadband_low_px_s;
cfg.kalman_db_high = ssot.fcs.kalman.velocity_deadband_high_px_s;
cfg.ego_tau = ssot.fcs.control.ego_tau_s;

% RL Wrapper (ssot_params.json)
cfg.rl_db_pan = ssot.fcs.rl.deadband_pan_deg;
cfg.rl_db_tilt = ssot.fcs.rl.deadband_tilt_deg;
cfg.rl_taper_pan = ssot.fcs.rl.taper_pan_deg;
cfg.rl_taper_tilt = ssot.fcs.rl.taper_tilt_deg;
cfg.rl_rev_damp = ssot.fcs.rl.reversal_damping;
cfg.rl_rev_hold = ssot.fcs.rl.reversal_hold_frames;
cfg.rl_in_flight = ssot.fcs.rl.in_flight_damping;
cfg.rl_accel_pan = ssot.fcs.rl.cmd_accel_pan_deg_s2;
cfg.rl_accel_tilt = ssot.fcs.rl.cmd_accel_tilt_deg_s2;
cfg.rl_d_alpha = ssot.fcs.rl.d_err_ema_alpha;
cfg.rl_d_scale = ssot.fcs.rl.d_err_scale;

% Build Constrained Linear MPC objects (Pan & Tilt)
% MV is u_step in deg/frame, so G_step(s) = (K/Ts) / (s*(tau*s + 1))
G_c = tf(cfg.K / Ts, [cfg.tau, 1, 0]);
G_d_nodelay = c2d(G_c, Ts, 'zoh');
G_d = G_d_nodelay;
G_d.InputDelay = cfg.delay_frames;
plant_mpc = absorbDelay(ss(G_d));
plant_mpc = setmpcsignals(plant_mpc, 'MV', 1, 'MO', 1);

mpc_pan = mpc(plant_mpc, Ts);
mpc_pan.PredictionHorizon = 15;
mpc_pan.ControlHorizon = 4;
mpc_pan.MV.Min = -cfg.max_step_pan;
mpc_pan.MV.Max = cfg.max_step_pan;
mpc_pan.MV.RateMin = -cfg.accel_pan * Ts^2;
mpc_pan.MV.RateMax = cfg.accel_pan * Ts^2;
mpc_pan.Weights.OV = 1.0;
mpc_pan.Weights.MV = 0.0;
mpc_pan.Weights.MVRate = 0.65;

mpc_tilt = mpc(plant_mpc, Ts);
mpc_tilt.PredictionHorizon = 15;
mpc_tilt.ControlHorizon = 4;
mpc_tilt.MV.Min = -cfg.max_step_tilt;
mpc_tilt.MV.Max = cfg.max_step_tilt;
mpc_tilt.MV.RateMin = -cfg.accel_tilt * Ts^2;
mpc_tilt.MV.RateMax = cfg.accel_tilt * Ts^2;
mpc_tilt.Weights.OV = 1.0;
mpc_tilt.Weights.MV = 0.0;
mpc_tilt.Weights.MVRate = 0.85;

% Suppress MPC console messages during loop
mpcverbosity('off');

% ------------------------------------------------------------------------------
% 2. RUN BENCHMARK ACROSS 3 SCENARIOS x 5 CONTROLLERS
% ------------------------------------------------------------------------------
ctrl_names = {'Tip-1 P', 'P + Kalman VFF', 'Smith Predictor', 'Linear MPC', '15-D PPO RL'};
ctrl_ids   = {'p', 'pvff', 'smith', 'mpc', 'rl'};
scen_names = {'P0 Static (5s)', 'P7 Figure-8 (10s)', 'P5 Zigzag (8s)'};
scen_ids   = {'P0', 'P7', 'P5'};

nC = length(ctrl_ids);
nS = length(scen_ids);

res = cell(nS, nC);
rms_comb = zeros(nS, nC);
lock_pct = zeros(nS, nC);
flip_pct = zeros(nS, nC);
cpu_ms   = zeros(nS, nC);

for s_idx = 1:nS
    for c_idx = 1:nC
        r = run_scenario(scen_ids{s_idx}, ctrl_ids{c_idx}, cfg, policy, mpc_pan, mpc_tilt, G_d_nodelay);
        res{s_idx, c_idx} = r;
        rms_comb(s_idx, c_idx) = r.rms_comb;
        lock_pct(s_idx, c_idx) = r.lock_pct;
        flip_pct(s_idx, c_idx) = r.flip_pct;
        cpu_ms(s_idx, c_idx)   = r.cpu_ms;
    end
end

fprintf('--- BENCHMARK SUMMARY (NONLINEAR 2-AXIS PLANT: 90ms DELAY, 1.61 deg BACKLASH, 0.1 deg QUANT) ---\n');
fprintf('%-18s | %-16s | %8s | %8s | %8s | %9s\n', 'Scenario', 'Controller', 'RMS(deg)', 'Lock(%)', 'Flip(%)', 'CPU(ms/f)');
fprintf('%s\n', repmat('-', 1, 82));
for s_idx = 1:nS
    for c_idx = 1:nC
        fprintf('%-18s | %-16s | %8.3f | %8.1f | %8.2f | %9.4f\n', ...
            scen_names{s_idx}, ctrl_names{c_idx}, ...
            rms_comb(s_idx, c_idx), lock_pct(s_idx, c_idx), flip_pct(s_idx, c_idx), cpu_ms(s_idx, c_idx));
    end
    fprintf('%s\n', repmat('-', 1, 82));
end

mean_rms  = mean(rms_comb, 1);
mean_lock = mean(lock_pct, 1);
mean_flip = mean(flip_pct, 1);
mean_cpu  = mean(cpu_ms, 1);

% ------------------------------------------------------------------------------
% 3. FIGURE 10: MPC vs SMITH vs P vs P+VFF vs 15-D PPO RL BENCHMARK
% ------------------------------------------------------------------------------
c_map = [
    0.106, 0.310, 0.447; % Tip-1 P: Navy
    0.067, 0.478, 0.396; % P+VFF: Teal
    0.725, 0.467, 0.055; % Smith: Amber
    0.663, 0.196, 0.149; % Linear MPC: Crimson
    0.424, 0.204, 0.514; % 15-D PPO RL: Purple
];

fig10 = create_thesis_figure([70, 70, 1280, 860], 'Turret FCS - MPC & Controller Benchmark');

% Panel 1: P0 Static Lock Backlash Hunting Comparison (t = 1.5..5.0 s zoom)
ax1 = subplot(2, 2, 1);
hold on; grid on; box on;
for c_idx = 1:nC
    r = res{1, c_idx};
    m = r.t >= 1.0;
    plot(r.t(m), r.err_pan(m), 'Color', c_map(c_idx, :), 'LineWidth', 1.7, ...
        'DisplayName', sprintf('%s (Flip=%.1f%%)', ctrl_names{c_idx}, r.flip_pct));
end
yline(cfg.db_pan, ':', 'Color', [0.25 0.25 0.25], 'LineWidth', 1.2, 'HandleVisibility', 'off');
yline(-cfg.db_pan, ':', 'Color', [0.25 0.25 0.25], 'LineWidth', 1.2, 'HandleVisibility', 'off');
xlim([1.0, 5.0]); ylim([-2.2, 2.2]);
xlabel('Time (s)', 'FontSize', 10, 'FontWeight', 'bold');
ylabel('Pan Error (deg)', 'FontSize', 10, 'FontWeight', 'bold');
title('Panel 1: Static Lock (P0) — Backlash Hunting vs Quiet Lock', 'FontSize', 10.5, 'FontWeight', 'bold');
legend('Location', 'northeast', 'FontSize', 7.6);

% Panel 2: P7 2D Figure-8 Combined Radial Error
ax2 = subplot(2, 2, 2);
hold on; grid on; box on;
for c_idx = 1:nC
    r = res{2, c_idx};
    plot(r.t, r.err_rad, 'Color', c_map(c_idx, :), 'LineWidth', 1.6, ...
        'DisplayName', sprintf('%s (RMS=%.2f°, Lock=%.1f%%)', ctrl_names{c_idx}, r.rms_comb, r.lock_pct));
end
yline(cfg.lock_gate, '--', 'Color', [0.1 0.55 0.35], 'LineWidth', 1.3, 'DisplayName', 'Lock Gate (1.50°)');
xlim([0, 10.0]); ylim([0, 6.5]);
xlabel('Time (s)', 'FontSize', 10, 'FontWeight', 'bold');
ylabel('Combined Radial Error (deg)', 'FontSize', 10, 'FontWeight', 'bold');
title('Panel 2: 2D Figure-8 Maneuver (P7) — Radial Tracking Error', 'FontSize', 10.5, 'FontWeight', 'bold');
legend('Location', 'northeast', 'FontSize', 7.5);

% Panel 3: Grouped Bar Comparison on Dynamic Maneuvers (Mean P7 + P5)
ax3 = subplot(2, 2, 3);
dyn_rms  = mean(rms_comb(2:3, :), 1);
dyn_lock = mean(lock_pct(2:3, :), 1);
dyn_flip = mean(flip_pct(1:3, :), 1);
b = bar(1:nC, [dyn_rms(:), dyn_lock(:)/15.0, dyn_flip(:)/3.0], 'grouped');
b(1).FaceColor = c_map(1, :); b(1).DisplayName = 'Dynamic RMS (deg)';
b(2).FaceColor = c_map(2, :); b(2).DisplayName = 'Dynamic Lock % / 15';
b(3).FaceColor = c_map(4, :); b(3).DisplayName = 'Mean Flip % / 3';
set(ax3, 'XTick', 1:nC, 'XTickLabel', ctrl_names, 'FontSize', 9);
xtickangle(12);
grid on; box on;
ylabel('Normalized Metric Scale', 'FontSize', 10, 'FontWeight', 'bold');
title('Panel 3: Dynamic Accuracy, Lock Rate & Chattering Trade-Off', 'FontSize', 10.5, 'FontWeight', 'bold');
legend('Location', 'northwest', 'FontSize', 7.8);
for c_idx = 1:nC
    text(c_idx - 0.23, dyn_rms(c_idx) + 0.15, sprintf('%.2f°', dyn_rms(c_idx)), 'FontSize', 7.5, 'HorizontalAlignment', 'center');
    text(c_idx, dyn_lock(c_idx)/15.0 + 0.15, sprintf('%.0f%%', dyn_lock(c_idx)), 'FontSize', 7.5, 'HorizontalAlignment', 'center');
    text(c_idx + 0.23, dyn_flip(c_idx)/3.0 + 0.15, sprintf('%.1f%%', dyn_flip(c_idx)), 'FontSize', 7.5, 'HorizontalAlignment', 'center');
end
ylim([0, max([dyn_rms, dyn_lock/15.0, dyn_flip/3.0]) * 1.28]);

% Panel 4: Accuracy vs Compute Latency Pareto Trade-Off
ax4 = subplot(2, 2, 4);
hold on; grid on; box on;
for c_idx = 1:nC
    scatter(mean_cpu(c_idx), dyn_rms(c_idx), 160, c_map(c_idx, :), 'filled', ...
        'MarkerEdgeColor', [0.1 0.1 0.1], 'LineWidth', 1.1, ...
        'DisplayName', sprintf('%s (%.3f ms, %.2f°)', ctrl_names{c_idx}, mean_cpu(c_idx), dyn_rms(c_idx)));
    text(mean_cpu(c_idx) * 1.15, dyn_rms(c_idx) + 0.05, ctrl_names{c_idx}, ...
        'Color', c_map(c_idx, :), 'FontSize', 8.5, 'FontWeight', 'bold');
end
set(ax4, 'XScale', 'log');
xlim([min(mean_cpu)*0.4, max(mean_cpu)*4.5]);
ylim([min(dyn_rms)*0.78, max(dyn_rms)*1.18]);
xlabel('Per-Frame Solve Time (ms/frame, log scale)', 'FontSize', 10, 'FontWeight', 'bold');
ylabel('Mean Dynamic Tracking RMS (deg)', 'FontSize', 10, 'FontWeight', 'bold');
title('Panel 4: Pareto Trade-Off — Dynamic RMS vs Computational Cost', 'FontSize', 10.5, 'FontWeight', 'bold');
legend('Location', 'northeast', 'FontSize', 7.5);

sgtitle('Turret FCS — Constrained Linear MPC & Smith Predictor vs Tip-1 P, P+VFF, and 15-D PPO RL', ...
    'FontSize', 11.8, 'FontWeight', 'bold', 'Color', [0.05 0.05 0.05]);

fig10_path = fullfile(fig_dir, 'matlab_fig7_mpc_benchmark.png');
save_thesis_figure(fig10, fig10_path);
fprintf('>>> Saved 300 DPI MPC Benchmark Figure: %s\n', fig10_path);
mpcverbosity('on');

% ==============================================================================
% SIMULATION ENGINE (IDENTICAL NONLINEAR PLANT FOR ALL 5 CONTROLLERS)
% ==============================================================================
function out = run_scenario(scen_id, ctrl_id, cfg, policy, mpc_pan, mpc_tilt, G_d_nodelay)
    Ts = cfg.Ts;
    sub_steps = 10;
    dt_sub = Ts / sub_steps;
    if strcmp(scen_id, 'P0')
        T_end = 5.0;
    elseif strcmp(scen_id, 'P7')
        T_end = 10.0;
    else
        T_end = 8.0;
    end
    N = round(T_end / Ts);
    t = (0:N-1)' * Ts;

    % Reference trajectories
    ref_pan  = zeros(N, 1);
    ref_tilt = zeros(N, 1);
    for k = 1:N
        tk = t(k);
        if strcmp(scen_id, 'P0')
            ref_pan(k) = 6.0;
            ref_tilt(k) = 3.0;
        elseif strcmp(scen_id, 'P7')
            ref_pan(k)  = 12.0 * sin(2*pi*0.18*tk);
            ref_tilt(k) = 6.0  * sin(2*pi*0.36*tk);
        else % P5 Zigzag
            p_cyc = mod(tk, 4.0) / 4.0;
            tri = 2.0 * abs(2.0 * (p_cyc - floor(p_cyc + 0.5))) - 1.0;
            ref_pan(k)  = 11.0 * tri;
            ref_tilt(k) = 4.5  * (-tri);
        end
    end

    % Plant state (position backlash + 1st-order servo lag + 3-frame transport delay)
    pos_pan = 0.0;  pos_tilt = 0.0;
    lag_pan = 0.0;  lag_tilt = 0.0;
    cmd_tot_pan = 0.0; cmd_tot_tilt = 0.0;
    res_pan = 0.0; res_tilt = 0.0;
    half_bl = 0.5 * cfg.backlash_deg;
    alpha_sub = exp(-dt_sub / cfg.tau);

    delay_buf_pan  = zeros(cfg.delay_frames + 1, 1);
    delay_buf_tilt = zeros(cfg.delay_frames + 1, 1);
    err_delay_pan  = zeros(cfg.delay_frames + 1, 1);
    err_delay_tilt = zeros(cfg.delay_frames + 1, 1);

    % Fixed deterministic measurement noise
    rng(101);
    noise_pan  = atand(cfg.noise_px * randn(N, 1) / cfg.fx);
    noise_tilt = atand(cfg.noise_px * randn(N, 1) / cfg.fy);

    % Controller states
    ema_pan = 0.0; ema_tilt = 0.0; has_ema = false;
    prev_spd_pan = 0.0; prev_spd_tilt = 0.0;
    h_pan = [0, 0, 0]; h_tilt = [0, 0, 0];

    % Kalman + ego states for P+VFF (mirrors ServoMotionEstimator with backlash)
    x_kf = [0; 0; 0; 0];
    P_kf = diag([cfg.kalman_r, cfg.kalman_r, 90000, 90000]);
    kf_init = false;
    ego_drive = [0; 0];
    ego_pos = [0; 0];
    ego_rep = [0; 0];
    ego_q = zeros(cfg.delay_frames, 2);

    % Classical Smith Predictor internal delay-free model states
    [An, Bn, Cn, Dn] = ssdata(ss(G_d_nodelay));
    x_sp_pan  = zeros(size(An, 1), 1);
    x_sp_tilt = zeros(size(An, 1), 1);
    y_sp_hist_pan  = zeros(cfg.delay_frames + 1, 1);
    y_sp_hist_tilt = zeros(cfg.delay_frames + 1, 1);

    % MPC states
    x_mpc_pan  = mpcstate(mpc_pan);
    x_mpc_tilt = mpcstate(mpc_tilt);

    % RL states
    last_err_norm = [0; 0];
    d_err_filt = [0; 0];
    has_prev_rl = false;
    act_hist = zeros(4, 2);
    last_act = [0, 0];
    rev_timer = [0, 0];
    bl_cmd = [0, 0]; bl_lag = [0, 0]; bl_out = [0, 0]; gear_dir = [0, 0];

    err_pan_log  = zeros(N, 1);
    err_tilt_log = zeros(N, 1);
    cmd_pan_log  = zeros(N, 1);
    cmd_tilt_log = zeros(N, 1);
    cpu_times    = zeros(N, 1);

    for k = 1:N
        true_err_pan  = ref_pan(k)  - pos_pan;
        true_err_tilt = ref_tilt(k) - pos_tilt;
        err_pan_log(k)  = true_err_pan;
        err_tilt_log(k) = true_err_tilt;

        % Delayed optical error measurement (total loop delay = 3 frames = 90 ms)
        err_delay_pan  = [true_err_pan;  err_delay_pan(1:end-1)];
        err_delay_tilt = [true_err_tilt; err_delay_tilt(1:end-1)];
        delay_buf_pan  = [pos_pan;  delay_buf_pan(1:end-1)];
        delay_buf_tilt = [pos_tilt; delay_buf_tilt(1:end-1)];
        meas_err_pan  = err_delay_pan(end)  + noise_pan(k);
        meas_err_tilt = err_delay_tilt(end) + noise_tilt(k);

        t_c0 = tic;
        u_pan = 0.0; u_tilt = 0.0;

        if strcmp(ctrl_id, 'p') || strcmp(ctrl_id, 'pvff')
            if ~has_ema
                ema_pan = meas_err_pan; ema_tilt = meas_err_tilt; has_ema = true;
            else
                ema_pan  = cfg.alpha_ema * meas_err_pan  + (1 - cfg.alpha_ema) * ema_pan;
                ema_tilt = cfg.alpha_ema * meas_err_tilt + (1 - cfg.alpha_ema) * ema_tilt;
            end
            [u_p_fb, ~] = p_axis_step(ema_pan, cfg.kp_pan, cfg.db_pan, cfg.accel_pan, prev_spd_pan, Ts, cfg.max_step_pan, cfg.in_flight_damping, h_pan);
            [u_t_fb, ~] = p_axis_step(ema_tilt, cfg.kp_tilt, cfg.db_tilt, cfg.accel_tilt, prev_spd_tilt, Ts, cfg.max_step_tilt, cfg.in_flight_damping, h_tilt);
            vff_p = 0.0; vff_t = 0.0;

            if strcmp(ctrl_id, 'pvff')
                % Ego pixel shift from delayed servo model
                ego_step = ego_q(1, :);
                ego_dx = -cfg.fx * tand(ego_step(1));
                ego_dy =  cfg.fy * tand(ego_step(2));
                mx = cfg.fx * tand(meas_err_pan);
                my = -cfg.fy * tand(meas_err_tilt);
                [x_kf, P_kf, kf_init, vx_s, vy_s] = kf_step(x_kf, P_kf, kf_init, mx, my, ego_dx, ego_dy, Ts, cfg.kalman_r, cfg.kalman_sigma_a, cfg.kalman_db_low, cfg.kalman_db_high);
                vp = rad2deg(vx_s / cfg.fx);
                vt = rad2deg(-vy_s / cfg.fy);
                vff_p = max(-cfg.vff_max_pan,  min(cfg.vff_max_pan,  vff_db(vp, cfg.vff_db_low, cfg.vff_db_high) * cfg.vff_gain)) * Ts;
                vff_t = max(-cfg.vff_max_tilt, min(cfg.vff_max_tilt, vff_db(vt, cfg.vff_db_low, cfg.vff_db_high) * cfg.vff_gain)) * Ts;
            end

            u_pan  = max(-cfg.max_step_pan,  min(cfg.max_step_pan,  u_p_fb + vff_p));
            u_tilt = max(-cfg.max_step_tilt, min(cfg.max_step_tilt, u_t_fb + vff_t));
            u_fb_p = u_pan - vff_p;
            u_fb_t = u_tilt - vff_t;
            h_pan  = [u_fb_p, h_pan(1), h_pan(2)];
            h_tilt = [u_fb_t, h_tilt(1), h_tilt(2)];
            prev_spd_pan  = u_fb_p / Ts;
            prev_spd_tilt = u_fb_t / Ts;

            if strcmp(ctrl_id, 'pvff')
                ego_drive = ego_drive + ([cmd_tot_pan; cmd_tot_tilt] + [u_pan; u_tilt] - ego_drive) * (1 - exp(-Ts / cfg.ego_tau));
                for ax = 1:2
                    df = ego_drive(ax) - ego_pos(ax);
                    if df > half_bl, ego_pos(ax) = ego_drive(ax) - half_bl;
                    elseif df < -half_bl, ego_pos(ax) = ego_drive(ax) + half_bl; end
                end
                raw_ego_step = ego_pos - ego_rep;
                raw_ego_step(abs(raw_ego_step) < cfg.quant_deg) = 0.0;
                ego_rep = ego_rep + raw_ego_step;
                ego_q = [ego_q(2:end, :); raw_ego_step'];
            end

        elseif strcmp(ctrl_id, 'smith')
            % Classical discrete Smith Predictor: y_hat(k) = y_m(k) + y_nd(k) - y_nd(k-d)
            y_nd_pan  = Cn * x_sp_pan  + Dn * 0;
            y_nd_tilt = Cn * x_sp_tilt + Dn * 0;
            y_sp_hist_pan  = [y_nd_pan;  y_sp_hist_pan(1:end-1)];
            y_sp_hist_tilt = [y_nd_tilt; y_sp_hist_tilt(1:end-1)];
            pred_err_pan  = meas_err_pan  - (y_nd_pan  - y_sp_hist_pan(end));
            pred_err_tilt = meas_err_tilt - (y_nd_tilt - y_sp_hist_tilt(end));
            u_pan  = max(-cfg.max_step_pan,  min(cfg.max_step_pan,  cfg.kp_pan  * pred_err_pan));
            u_tilt = max(-cfg.max_step_tilt, min(cfg.max_step_tilt, cfg.kp_tilt * pred_err_tilt));
            x_sp_pan  = An * x_sp_pan  + Bn * u_pan;
            x_sp_tilt = An * x_sp_tilt + Bn * u_tilt;

        elseif strcmp(ctrl_id, 'mpc')
            % Pass delayed turret pose & target reference so (ref - y_meas) = meas_err
            y_m_pan  = delay_buf_pan(end)  - noise_pan(k);
            y_m_tilt = delay_buf_tilt(end) - noise_tilt(k);
            r_m_pan  = y_m_pan  + meas_err_pan;
            r_m_tilt = y_m_tilt + meas_err_tilt;
            u_pan  = mpcmove(mpc_pan,  x_mpc_pan,  y_m_pan,  r_m_pan);
            u_tilt = mpcmove(mpc_tilt, x_mpc_tilt, y_m_tilt, r_m_tilt);

        elseif strcmp(ctrl_id, 'rl')
            bx_px =  cfg.fx * tand(meas_err_pan);
            by_px = -cfg.fy * tand(meas_err_tilt);
            ex_n = max(-1.5, min(1.5, bx_px / 640.0));
            ey_n = max(-1.5, min(1.5, by_px / 360.0));
            if ~has_prev_rl
                last_err_norm = [ex_n; ey_n];
                d_err_filt = [0; 0];
                has_prev_rl = true;
            else
                rdx = (ex_n - last_err_norm(1)) / Ts * cfg.rl_d_scale;
                rdy = (ey_n - last_err_norm(2)) / Ts * cfg.rl_d_scale;
                d_err_filt(1) = cfg.rl_d_alpha * rdx + (1 - cfg.rl_d_alpha) * d_err_filt(1);
                d_err_filt(2) = cfg.rl_d_alpha * rdy + (1 - cfg.rl_d_alpha) * d_err_filt(2);
                last_err_norm = [ex_n; ey_n];
            end
            dex = max(-1.0, min(1.0, d_err_filt(1)));
            dey = max(-1.0, min(1.0, d_err_filt(2)));
            dist_n = ((2.0 - 0.5) / 4.5) * 2.0 - 1.0;
            obs = [ex_n; ey_n; dex; dey; dist_n; ...
                   act_hist(1,:)'; act_hist(2,:)'; act_hist(3,:)'; act_hist(4,:)'; ...
                   gear_dir(1); gear_dir(2)];
            act = rl_klein_predict(policy, obs);

            % Reversal damping
            damped = act;
            for ax = 1:2
                if act(ax) * last_act(ax) < 0.0
                    rev_timer(ax) = cfg.rl_rev_hold;
                end
                if rev_timer(ax) > 0
                    damped(ax) = damped(ax) * cfg.rl_rev_damp;
                    rev_timer(ax) = rev_timer(ax) - 1;
                end
            end

            % In-flight compensation + Hermite soft deadband taper
            if_p = cfg.rl_in_flight * (h_pan(1)  + 0.85*h_pan(2)  + 0.65*h_pan(3));
            if_t = cfg.rl_in_flight * (h_tilt(1) + 0.85*h_tilt(2) + 0.65*h_tilt(3));
            ep_c = meas_err_pan;
            if ep_c * if_p > 0, ep_c = max(0, abs(ep_c) - abs(if_p)) * sign(ep_c); end
            et_c = meas_err_tilt;
            if et_c * if_t > 0, et_c = max(0, abs(et_c) - abs(if_t)) * sign(et_c); end

            dp = damped(1) * cfg.max_step_pan  * hermite_taper(abs(ep_c), cfg.rl_db_pan,  cfg.rl_taper_pan);
            dt_d = damped(2) * cfg.max_step_tilt * hermite_taper(abs(et_c), cfg.rl_db_tilt, cfg.rl_taper_tilt);
            pzone_p = cfg.rl_db_pan  + max(1.5, 2.5 * cfg.rl_taper_pan);
            pzone_t = cfg.rl_db_tilt + max(1.5, 2.5 * cfg.rl_taper_tilt);
            if ep_c * dp < 0   && abs(ep_c) <= pzone_p, dp = 0.0; end
            if et_c * dt_d < 0 && abs(et_c) <= pzone_t, dt_d = 0.0; end
            if abs(ep_c) <= cfg.rl_db_pan && abs(et_c) <= cfg.rl_db_tilt
                dp = 0.0; dt_d = 0.0;
            end

            u_pan  = asym_accel_clip(dp,   prev_spd_pan,  cfg.rl_accel_pan,  Ts, cfg.max_step_pan);
            u_tilt = asym_accel_clip(dt_d, prev_spd_tilt, cfg.rl_accel_tilt, Ts, cfg.max_step_tilt);
            prev_spd_pan = u_pan / Ts; prev_spd_tilt = u_tilt / Ts;
            h_pan  = [u_pan,  h_pan(1),  h_pan(2)];
            h_tilt = [u_tilt, h_tilt(1), h_tilt(2)];
            applied_norm = [max(-1, min(1, u_pan/cfg.max_step_pan)), max(-1, min(1, u_tilt/cfg.max_step_tilt))];
            act_hist = [applied_norm; act_hist(1:3, :)];
            last_act = applied_norm;

            % Update backlash observer for gear_dir
            bl_cmd = bl_cmd + [u_pan, u_tilt];
            q_bl = round(bl_cmd / cfg.quant_deg) * cfg.quant_deg;
            a_zoh = 1.0 - exp(-Ts / cfg.tau);
            bl_lag = bl_lag + a_zoh * (q_bl - bl_lag);
            for ax = 1:2
                if bl_lag(ax) - bl_out(ax) > half_bl
                    bl_out(ax) = bl_lag(ax) - half_bl; gear_dir(ax) = 1.0;
                elseif bl_lag(ax) - bl_out(ax) < -half_bl
                    bl_out(ax) = bl_lag(ax) + half_bl; gear_dir(ax) = -1.0;
                end
            end
        end
        cpu_times(k) = toc(t_c0) * 1000.0;
        cmd_pan_log(k)  = u_pan;
        cmd_tilt_log(k) = u_tilt;

        % UART 0.1 deg quantization + residue accumulator
        if abs(u_pan) < 1e-6
            res_pan = 0.0; q_step_p = 0.0;
        else
            tp = u_pan + res_pan; q_step_p = round(tp / cfg.quant_deg) * cfg.quant_deg; res_pan = tp - q_step_p;
        end
        if abs(u_tilt) < 1e-6
            res_tilt = 0.0; q_step_t = 0.0;
        else
            tt = u_tilt + res_tilt; q_step_t = round(tt / cfg.quant_deg) * cfg.quant_deg; res_tilt = tt - q_step_t;
        end
        cmd_tot_pan  = cmd_tot_pan  + q_step_p;
        cmd_tot_tilt = cmd_tot_tilt + q_step_t;

        % Command goes directly to servo (3-frame transport delay is in err_delay)
        drv_p = cmd_tot_pan;
        drv_t = cmd_tot_tilt;

        for sub = 1:sub_steps
            lag_pan  = alpha_sub * lag_pan  + (1.0 - alpha_sub) * drv_p;
            lag_tilt = alpha_sub * lag_tilt + (1.0 - alpha_sub) * drv_t;
            if lag_pan > pos_pan + half_bl,      pos_pan = lag_pan - half_bl;
            elseif lag_pan < pos_pan - half_bl,  pos_pan = lag_pan + half_bl; end
            if lag_tilt > pos_tilt + half_bl,    pos_tilt = lag_tilt - half_bl;
            elseif lag_tilt < pos_tilt - half_bl, pos_tilt = lag_tilt + half_bl; end
        end
    end

    ss_idx = t >= 1.0;
    err_rad = hypot(err_pan_log, err_tilt_log);
    out.t = t;
    out.err_pan  = err_pan_log;
    out.err_tilt = err_tilt_log;
    out.err_rad  = err_rad;
    out.rms_comb = sqrt(mean(err_rad(ss_idx).^2));
    out.lock_pct = mean(abs(err_pan_log(ss_idx)) <= cfg.lock_gate & abs(err_tilt_log(ss_idx)) <= cfg.lock_gate) * 100.0;
    cp = cmd_pan_log(ss_idx);
    nz = cp(abs(cp) > 0.015);
    if length(nz) >= 2
        out.flip_pct = sum(diff(sign(nz)) ~= 0) / length(cp) * 100.0;
    else
        out.flip_pct = 0.0;
    end
    out.cpu_ms = mean(cpu_times(3:end));
end

function [step, spd] = p_axis_step(err, kp, db, accel, prev_spd, dt, max_step, damp, h)
    in_f = damp * (h(1) + 0.85 * h(2) + 0.65 * h(3));
    if err * in_f > 0
        pred_e = max(0.0, abs(err) - abs(in_f)) * sign(err);
    else
        pred_e = err;
    end
    eff = sign(pred_e) * max(abs(pred_e) - db, 0.0);
    des_spd = max(-max_step/dt, min(max_step/dt, (kp / dt) * eff));
    if des_spd * prev_spd >= 0 && abs(des_spd) < abs(prev_spd)
        spd = des_spd;
    elseif des_spd * prev_spd < 0
        rmp = max(prev_spd - accel*dt, min(prev_spd + accel*dt, des_spd));
        if rmp * prev_spd > 0, spd = 0.0; else, spd = rmp; end
    else
        spd = max(prev_spd - accel*dt, min(prev_spd + accel*dt, des_spd));
    end
    step = max(-max_step, min(max_step, spd * dt));
    spd = step / dt;
end

function step = asym_accel_clip(des_step, prev_spd, accel, dt, cap)
    des_spd = des_step / dt;
    if des_spd * prev_spd >= 0 && abs(des_spd) < abs(prev_spd)
        spd = des_spd;
    elseif des_spd * prev_spd < 0
        rmp = max(prev_spd - accel*dt, min(prev_spd + accel*dt, des_spd));
        if rmp * prev_spd > 0, spd = 0.0; else, spd = rmp; end
    else
        spd = max(prev_spd - accel*dt, min(prev_spd + accel*dt, des_spd));
    end
    step = max(-cap, min(cap, spd * dt));
end

function t_val = hermite_taper(e_abs, db, taper)
    if e_abs <= db, t_val = 0.0; return; end
    if e_abs >= db + taper, t_val = 1.0; return; end
    x = (e_abs - db) / max(1e-4, taper);
    t_val = x * x * (3.0 - 2.0 * x);
end

function out = vff_db(spd, low, high)
    m = abs(spd);
    if m <= low, out = 0.0; return; end
    if m >= high, out = spd; return; end
    out = spd * (m - low) / (high - low);
end

function [x, P, init_flag, svx, svy] = kf_step(x, P, init_flag, mx, my, ego_dx, ego_dy, dt, r_var, sigma_a, db_lo, db_hi)
    if ~init_flag
        x = [mx; my; 0; 0];
        P = diag([r_var, r_var, 90000, 90000]);
        init_flag = true;
        svx = 0; svy = 0; return;
    end
    F = [1 0 dt 0; 0 1 0 dt; 0 0 1 0; 0 0 0 1];
    q = sigma_a^2 * dt;
    Q = q * [dt^3/3 0 dt^2/2 0; 0 dt^3/3 0 dt^2/2; dt^2/2 0 dt 0; 0 dt^2/2 0 dt];
    xp = F * x;
    xp(1) = xp(1) + ego_dx;
    xp(2) = xp(2) + ego_dy;
    Pp = F * P * F' + Q;
    H = [1 0 0 0; 0 1 0 0];
    R = eye(2) * r_var;
    nu = [mx; my] - H * xp;
    S = H * Pp * H' + R;
    K = (Pp * H') / S;
    x = xp + K * nu;
    I_KH = eye(4) - K * H;
    P = 0.5 * (I_KH * Pp * I_KH' + K * R * K') + 0.5 * (I_KH * Pp * I_KH' + K * R * K')';
    spd = hypot(x(3), x(4));
    sc = max(0.0, min(1.0, (spd - db_lo) / max(1e-6, db_hi - db_lo)));
    svx = x(3) * sc; svy = x(4) * sc;
end

function act = rl_klein_predict(p, x)
    pm = ones(15, 1); tm = ones(15, 1);
    pm([1, 3, 6, 8, 10, 12, 14]) = -1;
    tm([2, 4, 7, 9, 11, 13, 15]) = -1;
    bm = pm .* tm;
    a00 = mlp_fwd(p, x);
    a10 = mlp_fwd(p, x .* pm) .* [-1; 1];
    a01 = mlp_fwd(p, x .* tm) .* [1; -1];
    a11 = -mlp_fwd(p, x .* bm);
    act = max(-1.0, min(1.0, 0.25 * (a00 + a10 + a01 + a11)));
end

function a = mlp_fwd(p, x)
    h1 = tanh(p.w1 * x + p.b1(:));
    h2 = tanh(p.w2 * h1 + p.b2(:));
    a  = max(-1.0, min(1.0, p.w3 * h2 + p.b3(:)));
end
