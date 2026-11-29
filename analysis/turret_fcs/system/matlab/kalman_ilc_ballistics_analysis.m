%% ==============================================================================
% TURRET MULTI-MISSION // KALMAN DARE, DART ILC & BASKET 3D SENSITIVITY
% ==============================================================================
% Module F:
%   1) FCS Target State Estimator (turret_fcs): Analytical discrete algebraic
%      Riccati equation (dare) steady-state covariance, Kalman gain, velocity
%      phase lag vs sigma_a, plus NIS (chi2 = 13.8155) outlier gate verification.
%   2) Dart Challenge 2D Crosswind ILC (turret_dart): Quadratic side-drag
%      contraction factor rho = |1 - gamma * J_actual/J_model| and 5-shot
%      bullseye convergence under crosswind w in [-3.0, +2.5] m/s.
%   3) Basket Challenge 3D Parallax & Cup-Mouth Sensitivity (turret_basket):
%      CAD v10 3D sensor-to-muzzle geometry + RK4 quadratic drag allowable
%      angle/velocity corridors for the 8.6 cm inner cup mouth (1.0 - 3.0 m).
%
% Output:
%   - analysis/turret_fcs/figures/matlab/matlab_fig9_kalman_dare_and_ilc_stability.png
% ==============================================================================

clear; clc; close all;

fprintf('====================================================================\n');
fprintf('  TURRET MULTI-MISSION // KALMAN DARE, DART ILC & BASKET 3D PROOF   \n');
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

c_navy   = [0.106, 0.310, 0.447];
c_crim   = [0.663, 0.196, 0.149];
c_teal   = [0.067, 0.478, 0.396];
c_purple = [0.424, 0.204, 0.514];
c_amber  = [0.725, 0.467, 0.055];

% ------------------------------------------------------------------------------
% 1. KALMAN FILTER STEADY-STATE DARE ANALYSIS (turret_fcs/kalman_filter.py)
% ------------------------------------------------------------------------------
Ts = 1.0 / 30.0;
F = [1.0, Ts; 0.0, 1.0];
H = [1.0, 0.0];
R_var = 4.8311;
sigma_opt = 303.95;
sigma_leg = 4.0;

sig_sweep = logspace(log10(4.0), log10(1200.0), 120);
vel_std_ss = zeros(size(sig_sweep));
lag_ms_025 = zeros(size(sig_sweep));
w_probe = 2 * pi * 0.25;
z_probe = exp(1j * w_probe * Ts);

for i = 1:length(sig_sweep)
    [vel_std_ss(i), lag_ms_025(i)] = eval_kalman_dare(F, H, Ts, R_var, sig_sweep(i), z_probe, w_probe);
end
[vstd_opt, lag_opt] = eval_kalman_dare(F, H, Ts, R_var, sigma_opt, z_probe, w_probe);
[vstd_leg, lag_leg] = eval_kalman_dare(F, H, Ts, R_var, sigma_leg, z_probe, w_probe);

fprintf('--- 1) KALMAN FILTER DARE PARETO (R = %.2f px^2) ---\n', R_var);
fprintf('  * Legacy  sigma_a = %.1f px/s^2:  SS Vel Std = %.2f px/s, Phase Lag @ 0.25Hz = %.1f ms\n', sigma_leg, vstd_leg, lag_leg);
fprintf('  * Optimal sigma_a = %.2f px/s^2: SS Vel Std = %.2f px/s, Phase Lag @ 0.25Hz = %.1f ms\n\n', sigma_opt, vstd_opt, lag_opt);

% ------------------------------------------------------------------------------
% 2. KALMAN NIS GATE & 100 PX OUTLIER VERIFICATION
% ------------------------------------------------------------------------------
N_sim = 3000;
rng(42);
pos_true = 220.0 * sin(2*pi*0.25*(0:N_sim-1)' * Ts);
meas_noise = sqrt(R_var) * randn(N_sim, 1);
is_glitch = rand(N_sim, 1) < 0.03;
is_glitch(1:10) = false;
meas = pos_true + meas_noise + is_glitch .* (sign(randn(N_sim, 1)) .* (120.0 + 30.0*rand(N_sim, 1)));

q_opt = sigma_opt^2 * Ts;
Q_opt = q_opt * [Ts^3/3, Ts^2/2; Ts^2/2, Ts];
x_k = [meas(1); 0];
P_k = diag([R_var, 90000.0]);
nis_nom = [];
glitch_caught = 0;
false_alarms = 0;
chi2_gate = 13.81551056;

for k = 2:N_sim
    xp = F * x_k;
    Pp = F * P_k * F' + Q_opt;
    nu = meas(k) - H * xp;
    S = H * Pp * H' + R_var;
    nis_1d = (nu^2) / S;
    % 2D isotropic proxy: sample orthogonal axis noise too so chi2(2) matches 2D filter
    nu_y = sqrt(R_var) * randn();
    nis_2d = nis_1d + (nu_y^2) / (S);

    if abs(nu) > 100.0 && nis_2d > chi2_gate
        if is_glitch(k)
            glitch_caught = glitch_caught + 1;
        else
            false_alarms = false_alarms + 1;
        end
        x_k = xp; P_k = Pp;
    else
        K_k = (Pp * H') / S;
        x_k = xp + K_k * nu;
        I_KH = eye(2) - K_k * H;
        P_k = I_KH * Pp * I_KH' + K_k * R_var * K_k';
        if ~is_glitch(k) && k > 20
            nis_nom(end+1) = nis_2d; %#ok<AGROW>
        end
    end
end
glitch_total = sum(is_glitch);
glitch_rate = 100.0 * glitch_caught / max(1, glitch_total);
fa_rate = 100.0 * false_alarms / max(1, N_sim - glitch_total);
fprintf('--- 2) KALMAN NIS GATE VERIFICATION (chi2 = %.2f, jump = 100 px) ---\n', chi2_gate);
fprintf('  * Mean Nominal NIS (2-DOF theory = 2.00): %.3f\n', mean(nis_nom));
fprintf('  * Glitch Rejection Rate: %.1f%% (%d/%d), False-Alarm Rate: %.2f%%\n\n', ...
    glitch_rate, glitch_caught, glitch_total, fa_rate);

% ------------------------------------------------------------------------------
% 3. DART CHALLENGE 2D CROSSWIND ILC CONTRACTION & CONVERGENCE (turret_dart)
% ------------------------------------------------------------------------------
k_drag_dart = (0.5 * 1.225 * 0.60 * 1.131e-4) / 0.00125; % 0.03325 1/m
k_side_dart = 0.53;                                     % 1/m
v0_dart = 10.0;
d_dart = 2.0;

gamma_grid = linspace(0.10, 1.50, 141);
mismatch_vals = [0.65, 1.00, 1.35]; % +/- 35% aerodynamic mismatch
rho_mat = zeros(length(mismatch_vals), length(gamma_grid));
for im = 1:length(mismatch_vals)
    rho_mat(im, :) = abs(1.0 - gamma_grid * mismatch_vals(im));
end

% 5-shot radial convergence under crosswind using exact quadratic model + ILC
winds = [1.5, 2.5, -3.0];
n_shots = 6;
err_shots = zeros(length(winds), n_shots);
pan_gain_ilc = 0.75;
for iw = 1:length(winds)
    w_true = winds(iw);
    w_est = 0.0;
    for sh = 1:n_shots
        dx_true = crosswind_drift(w_true, d_dart, v0_dart, k_drag_dart, k_side_dart);
        dx_comp = crosswind_drift(w_est,  d_dart, v0_dart, k_drag_dart, k_side_dart);
        horiz_err = dx_true - dx_comp;
        err_shots(iw, sh) = abs(horiz_err) * 100.0; % cm
        target_dx = dx_comp + pan_gain_ilc * horiz_err;
        % Invert quadratic crosswind drift via bisection (exact rl_ballistics.py logic)
        w_lo = -10.0; w_hi = 10.0;
        for b = 1:22
            w_m = 0.5 * (w_lo + w_hi);
            if crosswind_drift(w_m, d_dart, v0_dart, k_drag_dart, k_side_dart) < target_dx
                w_lo = w_m;
            else
                w_hi = w_m;
            end
        end
        w_est = 0.5 * (w_lo + w_hi);
    end
end
fprintf('--- 3) DART 2D CROSSWIND ILC CONVERGENCE (pan_gain = %.2f, d = %.1f m) ---\n', pan_gain_ilc, d_dart);
for iw = 1:length(winds)
    fprintf('  * Crosswind %+4.1f m/s: Shot1=%.2f cm -> Shot2=%.2f cm -> Shot3=%.2f cm -> Shot4=%.2f cm\n', ...
        winds(iw), err_shots(iw, 1), err_shots(iw, 2), err_shots(iw, 3), err_shots(iw, 4));
end
fprintf('\n');

% ------------------------------------------------------------------------------
% 4. BASKET CHALLENGE 3D PARALLAX & CUP-MOUTH SENSITIVITY (turret_basket)
% ------------------------------------------------------------------------------
k_drag_bask = (0.5 * 1.225 * 0.60 * 1.131e-4) / 0.0012; % 0.03464 1/m
g_acc = 9.80665;
r_in_cm = 4.30; % inner cup mouth radius = 4.3 cm (diameter 8.6 cm)
dist_vec = linspace(1.0, 3.0, 21);
sens_theta_cm_deg = zeros(size(dist_vec));
sens_vel_cm_mps   = zeros(size(dist_vec));
allow_dtheta_deg  = zeros(size(dist_vec));
allow_dv_mps      = zeros(size(dist_vec));

for id = 1:length(dist_vec)
    dm = dist_vec(id);
    [d_fl, dz] = basket_3d_geom(dm, -5.0);
    [th0, v0] = solve_basket_base(d_fl, dz, k_drag_bask, g_acc);
    [x0, ~] = basket_x_rim(d_fl, v0, deg2rad(th0), dz, k_drag_bask, g_acc);
    [xp, ~] = basket_x_rim(d_fl, v0, deg2rad(th0 + 0.10), dz, k_drag_bask, g_acc);
    [xm, ~] = basket_x_rim(d_fl, v0, deg2rad(th0 - 0.10), dz, k_drag_bask, g_acc);
    if ~isnan(xp) && ~isnan(xm)
        dx_dth = abs(xp - xm) / 0.20 * 100.0;
    elseif ~isnan(xp) && ~isnan(x0)
        dx_dth = abs(xp - x0) / 0.10 * 100.0;
    else
        dx_dth = abs(x0 - xm) / 0.10 * 100.0;
    end
    [vp, ~] = basket_x_rim(d_fl, v0 + 0.015, deg2rad(th0), dz, k_drag_bask, g_acc);
    [vm, ~] = basket_x_rim(d_fl, v0 - 0.015, deg2rad(th0), dz, k_drag_bask, g_acc);
    if ~isnan(vp) && ~isnan(vm)
        dx_dv = abs(vp - vm) / 0.030 * 100.0;
    elseif ~isnan(vp) && ~isnan(x0)
        dx_dv = abs(vp - x0) / 0.015 * 100.0;
    else
        dx_dv = abs(x0 - vm) / 0.015 * 100.0;
    end
    sens_theta_cm_deg(id) = dx_dth;
    sens_vel_cm_mps(id)   = dx_dv;
    allow_dtheta_deg(id)  = r_in_cm / max(dx_dth, 0.1);
    allow_dv_mps(id)      = r_in_cm / max(dx_dv, 0.1);
end
fprintf('--- 4) BASKET 3D PARALLAX & CUP-MOUTH SENSITIVITY (r_in = %.2f cm) ---\n', r_in_cm);
fprintf('  * @ 1.5 m: dx/dtheta = %.2f cm/deg (allow +/-%.2f deg), dx/dv = %.2f cm/(m/s) (allow +/-%.2f m/s)\n', ...
    sens_theta_cm_deg(6), allow_dtheta_deg(6), sens_vel_cm_mps(6), allow_dv_mps(6));
fprintf('  * @ 2.5 m: dx/dtheta = %.2f cm/deg (allow +/-%.2f deg), dx/dv = %.2f cm/(m/s) (allow +/-%.2f m/s)\n\n', ...
    sens_theta_cm_deg(16), allow_dtheta_deg(16), sens_vel_cm_mps(16), allow_dv_mps(16));

% ------------------------------------------------------------------------------
% 5. FIGURE 12: 4-PANEL MULTI-MISSION MATHEMATICAL VERIFICATION
% ------------------------------------------------------------------------------
fig12 = figure('Name', 'Turret Multi-Mission - Kalman DARE, Dart ILC & Basket Sensitivity', ...
    'Units', 'pixels', 'Position', [70, 70, 1280, 860], 'Color', [1 1 1]);

% Panel 1: Kalman DARE Pareto Curve
ax1 = subplot(2, 2, 1);
plot(lag_ms_025, vel_std_ss, 'Color', c_navy, 'LineWidth', 2.0, 'DisplayName', 'DARE Pareto Front (\sigma_a \in [4..1200])'); hold on;
scatter(lag_leg, vstd_leg, 90, c_crim, 'filled', 'DisplayName', sprintf('Legacy \\sigma_a=4 (Lag=%.0f ms)', lag_leg));
scatter(lag_opt, vstd_opt, 120, c_teal, 'filled', 'MarkerEdgeColor', 'k', 'DisplayName', sprintf('Optuna \\sigma_a=%.1f (Lag=%.1f ms, \\sigma_v=%.1f)', sigma_opt, lag_opt, vstd_opt));
grid on; box on;
xlim([0, max(lag_ms_025)*1.08]); ylim([0, max(vel_std_ss)*1.12]);
xlabel('Velocity Estimator Phase Lag @ 0.25 Hz (ms)', 'FontSize', 10, 'FontWeight', 'bold');
ylabel('Steady-State Velocity Std \surdP_{22} (px/s)', 'FontSize', 10, 'FontWeight', 'bold');
title('Panel 1: FCS Kalman DARE Riccati Noise-vs-Lag Pareto', 'FontSize', 10.5, 'FontWeight', 'bold');
legend('Location', 'northeast', 'FontSize', 7.8);

% Panel 2: Kalman NIS Chi-Square(2) & Gate Verification
ax2 = subplot(2, 2, 2);
histogram(nis_nom, 35, 'Normalization', 'pdf', 'FaceColor', c_navy, 'FaceAlpha', 0.72, 'EdgeColor', 'w', ...
    'DisplayName', sprintf('Nominal Empirical NIS (mean=%.2f)', mean(nis_nom))); hold on;
x_chi = linspace(0.05, 18, 300);
y_chi = 0.5 * exp(-0.5 * x_chi); % chi2(2) PDF = 0.5*exp(-x/2)
plot(x_chi, y_chi, 'Color', c_amber, 'LineWidth', 2.0, 'DisplayName', 'Theoretical \chi^2(2) PDF');
xline(chi2_gate, '--', 'Color', c_crim, 'LineWidth', 1.8, ...
    'DisplayName', sprintf('99.9%% Gate=%.2f (Catch=%.1f%%, FA=%.2f%%)', chi2_gate, glitch_rate, fa_rate));
grid on; box on;
xlim([0, 17]);
xlabel('Normalized Innovation Squared (NIS)', 'FontSize', 10, 'FontWeight', 'bold');
ylabel('Probability Density', 'FontSize', 10, 'FontWeight', 'bold');
title('Panel 2: FCS Kalman \chi^2(2) NIS Distribution & Glitch Gate', 'FontSize', 10.5, 'FontWeight', 'bold');
legend('Location', 'northeast', 'FontSize', 7.6);

% Panel 3: Dart Crosswind ILC Contraction & Convergence
ax3 = subplot(2, 2, 3);
plot(1:n_shots, err_shots(1, :), '-o', 'Color', c_navy, 'LineWidth', 1.9, 'DisplayName', 'w = +1.5 m/s'); hold on;
plot(1:n_shots, err_shots(2, :), '-s', 'Color', c_teal, 'LineWidth', 1.9, 'DisplayName', 'w = +2.5 m/s');
plot(1:n_shots, err_shots(3, :), '-^', 'Color', c_purple, 'LineWidth', 1.9, 'DisplayName', 'w = -3.0 m/s');
yline(1.5, ':', 'Color', c_crim, 'LineWidth', 1.4, 'DisplayName', 'Bullseye Radius (1.5 cm)');
text(2.6, 5.2, sprintf('Contraction Factor:\n\\rho(\\gamma=0.75) = 0.25 < 1\n(4× Error Drop / Shot)'), ...
    'FontSize', 8.5, 'FontWeight', 'bold', 'Color', c_amber, 'BackgroundColor', [1 1 1], 'EdgeColor', [0.85 0.85 0.85]);
grid on; box on;
xlim([1, n_shots]); ylim([0, max(err_shots(:))*1.15]);
xlabel('Shot Iteration k (ILC Update Cycle)', 'FontSize', 10, 'FontWeight', 'bold');
ylabel('Horizontal Impact Error (cm)', 'FontSize', 10, 'FontWeight', 'bold');
title('Panel 3: Dart 2D Quadratic Crosswind ILC Convergence (\gamma_{pan}=0.75)', 'FontSize', 10.5, 'FontWeight', 'bold');
legend('Location', 'northeast', 'FontSize', 7.8);

% Panel 4: Basket 3D Cup-Mouth Allowable Error Corridor
ax4 = subplot(2, 2, 4);
yyaxis left;
plot(dist_vec, allow_dtheta_deg, '-o', 'Color', c_navy, 'LineWidth', 1.9, 'MarkerSize', 4.5, 'DisplayName', 'Allowable |\Delta\theta| (deg)'); hold on;
yline(0.25, '--', 'Color', c_crim, 'LineWidth', 1.3, 'DisplayName', 'Settle Gate (0.25°)');
yline(0.805, ':', 'Color', c_amber, 'LineWidth', 1.3, 'DisplayName', 'Half-Backlash (0.805°)');
ylabel('Max Tilt Error for Basket (deg)', 'FontSize', 10, 'FontWeight', 'bold', 'Color', c_navy);
ylim([0, max(allow_dtheta_deg)*1.2]);
ax4.YAxis(1).Color = c_navy;

yyaxis right;
plot(dist_vec, allow_dv_mps, '--s', 'Color', c_teal, 'LineWidth', 1.8, 'MarkerSize', 4.5, 'DisplayName', 'Allowable |\Delta v_0| (m/s)');
ylabel('Max Muzzle Speed Error (m/s)', 'FontSize', 10, 'FontWeight', 'bold', 'Color', c_teal);
ylim([0, max(allow_dv_mps)*1.35]);
ax4.YAxis(2).Color = c_teal;
grid on; box on;
xlim([1.0, 3.0]);
xlabel('Target Horizontal Distance (m)', 'FontSize', 10, 'FontWeight', 'bold');
title('Panel 4: Basket 3D Cup-Mouth (8.6 cm) Sensitivity Corridor', 'FontSize', 10.5, 'FontWeight', 'bold');
legend('Location', 'northeast', 'FontSize', 7.4);

sgtitle('Turret Multi-Mission — Kalman DARE Riccati, Dart Quadratic ILC & Basket 3D Sensitivity', ...
    'FontSize', 11.8, 'FontWeight', 'bold', 'Color', [0.05 0.05 0.05]);

fig12_path = fullfile(fig_dir, 'matlab_fig9_kalman_dare_and_ilc_stability.png');
exportgraphics(fig12, fig12_path, 'Resolution', 300, 'BackgroundColor', 'white');
close(fig12);
fprintf('>>> Saved 300 DPI Multi-Mission Analysis Figure: %s\n\n', fig12_path);

fprintf('====================================================================\n');
fprintf('  MODULE F COMPLETED SUCCESSFULLY!\n');
fprintf('====================================================================\n');

% ==============================================================================
% HELPER FUNCTIONS
% ==============================================================================
function [vel_std, lag_ms] = eval_kalman_dare(F, H, Ts, R_var, sigma_a, z_probe, w_probe)
    q = sigma_a^2 * Ts;
    Q = q * [Ts^3/3, Ts^2/2; Ts^2/2, Ts];
    P_ss = dare(F', H', Q, R_var);
    S_ss = H * P_ss * H' + R_var;
    K_ss = (P_ss * H') / S_ss;
    vel_std = sqrt(P_ss(2, 2));
    % Steady-state observer from y(k) to x_hat(k|k):
    % x_hat(k) = (I - K_ss*H)*F*x_hat(k-1) + K_ss*y(k)
    A_obs = (eye(2) - K_ss * H) * F;
    G_v = ([0, 1] / (z_probe * eye(2) - A_obs)) * (z_probe * K_ss);
    G_ideal_diff = 1j * w_probe;
    phase_err_rad = angle(G_v / G_ideal_diff);
    lag_ms = max(0.0, -phase_err_rad / w_probe * 1000.0);
end

function dx = crosswind_drift(wind_mps, dist_m, v0, k_drag, k_side)
    w_abs = abs(wind_mps);
    if w_abs < 1e-6
        dx = 0.0; return;
    end
    v_avg = max(1.0, v0 * exp(-0.5 * k_drag * dist_m));
    t_f = dist_m / v_avg;
    d_mag = w_abs * t_f - log1p(k_side * w_abs * t_f) / k_side;
    dx = sign(wind_mps) * d_mag;
end

function [d_fl, dz] = basket_3d_geom(dist_m, cam_tilt_deg)
    ct = deg2rad(cam_tilt_deg);
    y_cam = 0.055 * cos(ct) + 0.0314 * sin(ct);
    z_cam = 0.055 * sin(ct) - 0.0314 * cos(ct);
    r_cam = max(0.30, dist_m - 0.055);
    y_cup = y_cam + r_cam * cos(ct);
    z_rim = z_cam + r_cam * sin(ct) + 0.011;
    th_est = deg2rad(23.5);
    r_muz = 0.075 * cos(th_est) - 0.0256 * sin(th_est);
    z_muz = 0.075 * sin(th_est) + 0.0256 * cos(th_est);
    d_fl = max(0.50, y_cup - r_muz);
    dz = z_rim - z_muz;
end

function [th0, v0] = solve_basket_base(d_fl, dz, k_drag, g_acc)
    los_deg = rad2deg(atan2(dz, d_fl));
    th0 = min(40.0, max(20.0, max(25.0 - (d_fl - 1.2) * 1.2, los_deg + 19.0)));
    target_x = d_fl - 0.006;
    v_lo = 3.0; v_hi = 12.0;
    for b = 1:22
        vm = 0.5 * (v_lo + v_hi);
        [xr, hit_lip] = basket_x_rim(d_fl, vm, deg2rad(th0), dz, k_drag, g_acc);
        if hit_lip || (~isnan(xr) && xr < target_x)
            v_lo = vm;
        else
            v_hi = vm;
        end
    end
    v0 = 0.5 * (v_lo + v_hi);
end

function [x_rim, hit_lip] = basket_x_rim(dist_m, v0, th_rad, rim_y, k_drag, g_acc)
    dt = 0.002;
    x = 0.0; y = 0.0;
    vx = v0 * cos(th_rad); vy = v0 * sin(th_rad);
    front_x = dist_m - 0.045;
    x_stop = dist_m + 0.20;
    x_rim = NaN; hit_lip = false;
    t = 0.0;
    while t < 1.5 && x < x_stop
        px = x; py = y;
        [k1x, k1y, k1u, k1v] = deriv_b(vx, vy, k_drag, g_acc);
        [k2x, k2y, k2u, k2v] = deriv_b(vx+0.5*dt*k1u, vy+0.5*dt*k1v, k_drag, g_acc);
        [k3x, k3y, k3u, k3v] = deriv_b(vx+0.5*dt*k2u, vy+0.5*dt*k2v, k_drag, g_acc);
        [k4x, k4y, k4u, k4v] = deriv_b(vx+dt*k3u,     vy+dt*k3v,     k_drag, g_acc);
        x  = x  + (dt/6)*(k1x + 2*k2x + 2*k3x + k4x);
        y  = y  + (dt/6)*(k1y + 2*k2y + 2*k3y + k4y);
        vx = vx + (dt/6)*(k1u + 2*k2u + 2*k3u + k4u);
        vy = vy + (dt/6)*(k1v + 2*k2v + 2*k3v + k4v);
        t = t + dt;
        if px < front_x && front_x <= x && (x - px) > 1e-9
            ylip = py + ((front_x - px) / (x - px)) * (y - py);
            if ylip < rim_y
                hit_lip = true; return;
            end
        end
        if py >= rim_y && y < rim_y && vy < -0.30 && isnan(x_rim)
            x_rim = px + ((rim_y - py) / (y - py)) * (x - px);
        end
    end
end

function [dx, dy, ax, ay] = deriv_b(vx, vy, k_drag, g_acc)
    spd = hypot(vx, vy);
    dx = vx; dy = vy;
    ax = -k_drag * spd * vx;
    ay = -g_acc - k_drag * spd * vy;
end
