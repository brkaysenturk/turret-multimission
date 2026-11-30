%% ==============================================================================
% TURRET FCS // ROBUST CONTROL, EXACT Z-DOMAIN & DESCRIBING FUNCTION ANALYSIS
% ==============================================================================
% Module A (Dual-Axis v4.2: Pan Kp = 0.2792 / DB = 0.3092° & Tilt Kp = 0.1707 / DB = 0.2696°):
%   1) Exact discrete-time (ZOH, Ts = 1/30 s, z^-3 delay) sensitivity S(z) and
%      complementary sensitivity T(z) comparing Pure Tip-1 P vs P + 3-frame
%      Smith Predictor (in_flight_damping = 0.8942) + EMA (alpha = 0.9751)
%      for BOTH Pan and Tilt axes.
%   2) Robust Control Toolbox analysis: 27-corner parametric uncertainty grid
%      (K in [0.85, 1.15], tau in [20, 50] ms, delay in {2, 3, 4} frames) ->
%      worst-case Disk Margin (diskmargin) and mu-stability margin (robstab)
%      across Kp = 0.05..0.38, verifying BOTH Pan (0.2792) and Tilt (0.1707).
%   3) Exact Z-plane closed-loop pole map inside/outside unit circle |z|=1.
%   4) Describing function (-1/N(A)) limit-cycle proof for 1.61 deg backlash
%      vs Pan (±0.3092°) & Tilt (±0.2696°) Soft Deadband + nonlinear sweep.
%
% Outputs:
%   - analysis/turret_fcs/figures/matlab/matlab_fig4_robust_zdomain_sensitivity.png
%   - analysis/turret_fcs/figures/matlab/matlab_fig5_describing_function_limit_cycle.png
% ==============================================================================

clear; clc; close all;

fprintf('====================================================================\n');
fprintf('  TURRET FCS // DUAL-AXIS ROBUST & NONLINEAR LIMIT-CYCLE ANALYSIS   \n');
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

% Publication-grade academic styling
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
% 1. SSOT PARAMETERS (turret_fcs/config.py)
% ------------------------------------------------------------------------------
Ts = 1.0 / 30.0;                 % 30 FPS nominal sample period
K_nom = 0.985;                   % Nominal actuator gain
tau_nom = 0.0300;                % Nominal servo time constant (s)
d_nom = 3;                       % 3-frame transport delay (90 ms)
theta_nom = d_nom * Ts;          % Effective discrete delay (s)
backlash_deg = 1.61;             % MG996R centered backlash (deg)
kp_pan = 0.2792;                 % Production Pan Kp (v4.2 Trial #145)
kp_tilt = 0.1707;                % Production Tilt Kp (v4.2 Trial #145)
deadband_pan = 0.3092;           % Soft deadband Pan (deg)
deadband_tilt = 0.2696;          % Soft deadband Tilt (deg)
alpha_ema = 0.9751;              % Single-stage EMA alpha
in_flight_damping = 0.8942;      % 3-frame Smith Predictor coefficient

c_navy   = [0.106, 0.310, 0.447];
c_crim   = [0.663, 0.196, 0.149];
c_teal   = [0.067, 0.478, 0.396];
c_purple = [0.424, 0.204, 0.514];
c_amber  = [0.725, 0.467, 0.055];
c_slate  = [0.350, 0.380, 0.420];

% ------------------------------------------------------------------------------
% 2. EXACT DISCRETE PLANT, EMA & SMITH PREDICTOR (PAN & TILT)
% ------------------------------------------------------------------------------
z = tf('z', Ts);
G_c_nom = tf(K_nom / Ts, [tau_nom, 1, 0]);
G_d_nom = c2d(G_c_nom, Ts, 'zoh');
G_d_nom.InputDelay = d_nom;
G_d_nom_abs = absorbDelay(G_d_nom);

H_ema = tf([alpha_ema, 0], [1, -(1 - alpha_ema)], Ts);

C_smith_pan  = kp_pan  / (1 + kp_pan  * in_flight_damping * (z^(-1) + 0.85 * z^(-2) + 0.65 * z^(-3)));
C_smith_tilt = kp_tilt / (1 + kp_tilt * in_flight_damping * (z^(-1) + 0.85 * z^(-2) + 0.65 * z^(-3)));

L_pure_pan   = absorbDelay(kp_pan  * H_ema * G_d_nom);
L_smith_pan  = absorbDelay(C_smith_pan * H_ema * G_d_nom);
L_pure_tilt  = absorbDelay(kp_tilt * H_ema * G_d_nom);
L_smith_tilt = absorbDelay(C_smith_tilt * H_ema * G_d_nom);

S_pure_p  = feedback(1, L_pure_pan);    T_pure_p  = feedback(L_pure_pan, 1);
S_smith_p = feedback(1, L_smith_pan);   T_smith_p = feedback(L_smith_pan, 1);
S_pure_t  = feedback(1, L_pure_tilt);   T_pure_t  = feedback(L_pure_tilt, 1);
S_smith_t = feedback(1, L_smith_tilt);  T_smith_t = feedback(L_smith_tilt, 1);

w_nyq = pi / Ts;
w_grid = logspace(-1, log10(w_nyq * 0.995), 1500);

[mag_Sp, ~]  = bode(S_pure_p, w_grid);   mag_Sp  = squeeze(mag_Sp);
[mag_Tp, ~]  = bode(T_pure_p, w_grid);   mag_Tp  = squeeze(mag_Tp);
[mag_Ssp, ~] = bode(S_smith_p, w_grid);  mag_Ssp = squeeze(mag_Ssp);
[mag_Tsp, ~] = bode(T_smith_p, w_grid);  mag_Tsp = squeeze(mag_Tsp);
[mag_St, ~]  = bode(S_pure_t, w_grid);   mag_St  = squeeze(mag_St);
[mag_Tt, ~]  = bode(T_pure_t, w_grid);   mag_Tt  = squeeze(mag_Tt);
[mag_Sst, ~] = bode(S_smith_t, w_grid);  mag_Sst = squeeze(mag_Sst);
[mag_Tst, ~] = bode(T_smith_t, w_grid);  mag_Tst = squeeze(mag_Tst);

Ms_pure_p  = max(mag_Sp);   wbw_pure_p  = w_grid(find(20*log10(mag_Tp)  <= -3.0, 1, 'first'));
Ms_smith_p = max(mag_Ssp);  wbw_smith_p = w_grid(find(20*log10(mag_Tsp) <= -3.0, 1, 'first'));
Ms_pure_t  = max(mag_St);   wbw_pure_t  = w_grid(find(20*log10(mag_Tt)  <= -3.0, 1, 'first'));
Ms_smith_t = max(mag_Sst);  wbw_smith_t = w_grid(find(20*log10(mag_Tst) <= -3.0, 1, 'first'));

fprintf('--- 1) EXACT Z-DOMAIN SENSITIVITY & BANDWIDTH (PAN & TILT) ---\n');
fprintf('  * Pan  Pure P (Kp=%.4f):   Ms = %.3f (%.2f dB), -3dB BW = %.2f rad/s\n', kp_pan,  Ms_pure_p,  20*log10(Ms_pure_p),  wbw_pure_p);
fprintf('  * Pan  +Smith (damp=%.4f): Ms = %.3f (%.2f dB), -3dB BW = %.2f rad/s\n', in_flight_damping, Ms_smith_p, 20*log10(Ms_smith_p), wbw_smith_p);
fprintf('  * Tilt Pure P (Kp=%.4f):   Ms = %.3f (%.2f dB), -3dB BW = %.2f rad/s\n', kp_tilt, Ms_pure_t,  20*log10(Ms_pure_t),  wbw_pure_t);
fprintf('  * Tilt +Smith (damp=%.4f): Ms = %.3f (%.2f dB), -3dB BW = %.2f rad/s\n\n', in_flight_damping, Ms_smith_t, 20*log10(Ms_smith_t), wbw_smith_t);

% ------------------------------------------------------------------------------
% 3. ROBUST CONTROL: 27-CORNER PARAMETRIC GRID, DISK MARGIN & MU-ROBSTAB
% ------------------------------------------------------------------------------
K_vals   = [0.85, 0.985, 1.15];
tau_vals = [0.020, 0.030, 0.050];
d_vals   = [2, 3, 4];

rel_err_max = zeros(1, length(w_grid));
L_corners_resp = zeros(27, length(w_grid));
G_nom_resp = reshape(freqresp(G_d_nom_abs, w_grid), 1, []);
H_ema_resp = reshape(freqresp(H_ema, w_grid), 1, []);

idx_c = 0;
for iK = 1:length(K_vals)
    for itau = 1:length(tau_vals)
        for id = 1:length(d_vals)
            idx_c = idx_c + 1;
            Gc_tmp = tf(K_vals(iK) / Ts, [tau_vals(itau), 1, 0]);
            Gd_tmp = c2d(Gc_tmp, Ts, 'zoh');
            Gd_tmp.InputDelay = d_vals(id);
            Gd_tmp_abs = absorbDelay(Gd_tmp);
            G_c_resp = reshape(freqresp(Gd_tmp_abs, w_grid), 1, []);
            rel_err = abs(G_c_resp ./ G_nom_resp - 1.0);
            rel_err_max = max(rel_err_max, rel_err);
            L_corners_resp(idx_c, :) = kp_pan * H_ema_resp .* G_c_resp;
        end
    end
end

W_base_c = makeweight(0.18, [20.0, 1.0], 2.15);
W_base_d = c2d(W_base_c, Ts, 'tustin');
W_base_resp = abs(reshape(freqresp(W_base_d, w_grid), 1, []));
env_scale = max(rel_err_max ./ max(W_base_resp, 1e-6)) * 1.01;
W_u = env_scale * W_base_d;

Delta_u = ultidyn('Delta_u', [1, 1]);
G_unc = G_d_nom_abs * (1 + W_u * Delta_u);

kp_sweep        = linspace(0.05, 0.38, 34);
smith_poly      = z^(-1) + 0.85 * z^(-2) + 0.65 * z^(-3);
dgm_nom_dB      = zeros(size(kp_sweep));
dpm_nom_deg     = zeros(size(kp_sweep));
dgm_wc_d3_dB    = zeros(size(kp_sweep));
dgm_wc_d4_dB    = zeros(size(kp_sweep));
dpm_wc_d4_deg   = zeros(size(kp_sweep));
mu_stab_lb      = zeros(size(kp_sweep));
mu_stab_pure_lb = zeros(size(kp_sweep));

for ik = 1:length(kp_sweep)
    kp_i = kp_sweep(ik);
    C_smith_i = kp_i / (1 + kp_i * in_flight_damping * smith_poly);
    dm_nom = diskmargin(absorbDelay(C_smith_i * H_ema * G_d_nom));
    dgm_nom_dB(ik)  = 20 * log10(dm_nom.GainMargin(2));
    dpm_nom_deg(ik) = dm_nom.PhaseMargin(2);

    min_gm3 = inf; min_gm4 = inf; min_pm4 = inf;
    for iK = 1:length(K_vals)
        for itau = 1:length(tau_vals)
            Gc_tmp = tf(K_vals(iK) / Ts, [tau_vals(itau), 1, 0]);
            Gd3 = c2d(Gc_tmp, Ts, 'zoh'); Gd3.InputDelay = 3;
            dm3 = diskmargin(absorbDelay(C_smith_i * H_ema * Gd3));
            gm3_dB = 20 * log10(dm3.GainMargin(2));
            if dm3.PhaseMargin(2) <= 0, gm3_dB = 0; end
            min_gm3 = min(min_gm3, gm3_dB);

            Gd4 = c2d(Gc_tmp, Ts, 'zoh'); Gd4.InputDelay = 4;
            dm4 = diskmargin(absorbDelay(C_smith_i * H_ema * Gd4));
            gm4_dB = 20 * log10(dm4.GainMargin(2));
            pm4_deg = dm4.PhaseMargin(2);
            if pm4_deg <= 0, gm4_dB = 0; pm4_deg = 0; end
            min_gm4 = min(min_gm4, gm4_dB);
            min_pm4 = min(min_pm4, pm4_deg);
        end
    end
    dgm_wc_d3_dB(ik)  = min_gm3;
    dgm_wc_d4_dB(ik)  = min_gm4;
    dpm_wc_d4_deg(ik) = min_pm4;

    [sm_res, ~]      = robstab(feedback(C_smith_i * H_ema * G_unc, 1));
    [sm_pure_res, ~] = robstab(feedback(kp_i * H_ema * G_unc, 1));
    mu_stab_lb(ik)      = sm_res.LowerBound;
    mu_stab_pure_lb(ik) = sm_pure_res.LowerBound;
end

stab27_pan_smith  = 0;
stab27_tilt_smith = 0;
stab27_pure_pan   = 0;
for iK = 1:length(K_vals)
    for itau = 1:length(tau_vals)
        for id = 1:length(d_vals)
            Gc_tmp = tf(K_vals(iK) / Ts, [tau_vals(itau), 1, 0]);
            Gd_tmp = c2d(Gc_tmp, Ts, 'zoh'); Gd_tmp.InputDelay = d_vals(id);
            Gd_tmp_abs = absorbDelay(Gd_tmp);
            if max(abs(pole(feedback(C_smith_pan  * H_ema * Gd_tmp_abs, 1)))) < 1.0, stab27_pan_smith  = stab27_pan_smith + 1; end
            if max(abs(pole(feedback(C_smith_tilt * H_ema * Gd_tmp_abs, 1)))) < 1.0, stab27_tilt_smith = stab27_tilt_smith + 1; end
            if max(abs(pole(feedback(kp_pan       * H_ema * Gd_tmp_abs, 1)))) < 1.0, stab27_pure_pan   = stab27_pure_pan + 1; end
        end
    end
end

dm_pan             = diskmargin(L_pure_pan);
dm_pan_smith       = diskmargin(L_smith_pan);
dm_tilt            = diskmargin(L_pure_tilt);
dm_tilt_smith      = diskmargin(L_smith_tilt);
[sm_pan, ~]        = robstab(feedback(kp_pan       * H_ema * G_unc, 1));
[sm_pan_smith, ~]  = robstab(feedback(C_smith_pan  * H_ema * G_unc, 1));
[sm_tilt_smith, ~] = robstab(feedback(C_smith_tilt * H_ema * G_unc, 1));
[sm_30_smith, ~]   = robstab(feedback((0.30 / (1 + 0.30 * in_flight_damping * smith_poly)) * H_ema * G_unc, 1));

[~, idx_pan]  = min(abs(kp_sweep - kp_pan));
[~, idx_tilt] = min(abs(kp_sweep - kp_tilt));
[~, idx_30]   = min(abs(kp_sweep - 0.30));

fprintf('--- 2) ROBUST CONTROL MARGINS (PAN & TILT +SMITH vs PURE P) ---\n');
fprintf('  * Pan  Kp = %.4f: +Smith (%d/27) DGM=%.2f dB, DPM=%.1f°, WC(d=4)=%.2f dB, mu-LB=%.3f | Pure P (%d/27): DGM=%.2f dB, mu-LB=%.3f\n', ...
    kp_pan, stab27_pan_smith, 20*log10(dm_pan_smith.GainMargin(2)), dm_pan_smith.PhaseMargin(2), ...
    dgm_wc_d4_dB(idx_pan), sm_pan_smith.LowerBound, stab27_pure_pan, 20*log10(dm_pan.GainMargin(2)), sm_pan.LowerBound);
fprintf('  * Tilt Kp = %.4f: +Smith (%d/27) DGM=%.2f dB, DPM=%.1f°, WC(d=4)=%.2f dB, mu-LB=%.3f | Pure P DGM=%.2f dB, DPM=%.1f°\n', ...
    kp_tilt, stab27_tilt_smith, 20*log10(dm_tilt_smith.GainMargin(2)), dm_tilt_smith.PhaseMargin(2), ...
    dgm_wc_d4_dB(idx_tilt), sm_tilt_smith.LowerBound, 20*log10(dm_tilt.GainMargin(2)), dm_tilt.PhaseMargin(2));
fprintf('  * FAZ10 Kp = 0.3000 (+Smith): Nom DGM=%.2f dB, DPM=%.1f° | WC(d=4)=%.2f dB | mu-LB=%.3f\n\n', ...
    dgm_nom_dB(idx_30), dpm_nom_deg(idx_30), dgm_wc_d4_dB(idx_30), sm_30_smith.LowerBound);

% ------------------------------------------------------------------------------
% 4. FIGURE 4: Z-DOMAIN SENSITIVITY, ROBUST MARGINS, BODE ENVELOPE & POLES
% ------------------------------------------------------------------------------
fig4 = figure('Name', 'Turret FCS - Dual-Axis Robust & Z-Domain Stability Analysis', ...
    'Units', 'pixels', 'Position', [80, 80, 1280, 860], 'Color', [1 1 1]);

% Panel 1: Exact Z-Domain Sensitivity |S(z)| and Bandwidth |T(z)| (Pan + Tilt)
ax1 = subplot(2, 2, 1);
semilogx(w_grid, 20*log10(mag_Sp),  'Color', c_navy,   'LineWidth', 1.9, 'DisplayName', sprintf('|S| Pan P (Ms=%.2f)', Ms_pure_p)); hold on;
semilogx(w_grid, 20*log10(mag_Ssp), 'Color', c_teal,   'LineWidth', 1.9, 'DisplayName', sprintf('|S| Pan +Smith (Ms=%.2f)', Ms_smith_p));
semilogx(w_grid, 20*log10(mag_St),  'Color', c_purple, 'LineStyle', '-.', 'LineWidth', 1.7, 'DisplayName', sprintf('|S| Tilt P (Ms=%.2f)', Ms_pure_t));
semilogx(w_grid, 20*log10(mag_Sst), 'Color', c_amber,  'LineStyle', '-.', 'LineWidth', 1.7, 'DisplayName', sprintf('|S| Tilt +Smith (Ms=%.2f)', Ms_smith_t));
semilogx(w_grid, 20*log10(mag_Tsp), 'Color', c_teal,   'LineStyle', '--', 'LineWidth', 1.4, 'DisplayName', sprintf('|T| Pan +Smith (BW=%.1f)', wbw_smith_p));
semilogx(w_grid, 20*log10(mag_Tst), 'Color', c_amber,  'LineStyle', ':',  'LineWidth', 1.5, 'DisplayName', sprintf('|T| Tilt +Smith (BW=%.1f)', wbw_smith_t));
yline(6, ':', 'Color', c_crim, 'LineWidth', 1.1, 'DisplayName', 'Ms = 2.0 Limit (+6 dB)');
yline(0, 'k:', 'LineWidth', 0.9, 'HandleVisibility', 'off');
grid on; box on;
xlim([0.2, w_nyq]); ylim([-35, 15]);
xlabel('Frequency \omega (rad/s)', 'FontSize', 10, 'FontWeight', 'bold');
ylabel('Magnitude (dB)', 'FontSize', 10, 'FontWeight', 'bold');
title('Panel 1: Exact Z-Domain Sensitivity S(z) & Bandwidth T(z) (Pan & Tilt)', 'FontSize', 10.3, 'FontWeight', 'bold');
legend('Location', 'southwest', 'FontSize', 7.3);

% Panel 2: Robust Disk Margin & mu-Stability Margin vs Kp (Production +Smith vs Pure P)
ax2 = subplot(2, 2, 2);
yyaxis left;
plot(kp_sweep, dgm_nom_dB, 'Color', c_navy, 'LineWidth', 1.9, 'DisplayName', 'Nominal DGM +Smith (d=3)'); hold on;
plot(kp_sweep, dgm_wc_d3_dB, 'Color', c_amber, 'LineStyle', '-.', 'LineWidth', 1.7, 'DisplayName', 'Worst-Case DGM +Smith (d=3, K/\tau)');
plot(kp_sweep, dgm_wc_d4_dB, 'Color', c_crim, 'LineWidth', 1.9, 'DisplayName', 'Worst-Case DGM +Smith (d=4, 120ms)');
ylabel('Disk Gain Margin (dB)', 'FontSize', 10, 'FontWeight', 'bold', 'Color', c_navy);
ylim([0, 16]);
ax2.YAxis(1).Color = c_navy;

yyaxis right;
plot(kp_sweep, mu_stab_lb, 'Color', c_purple, 'LineStyle', '--', 'LineWidth', 1.9, 'DisplayName', '+Smith \mu-Stability (robstab LB)');
plot(kp_sweep, mu_stab_pure_lb, 'Color', c_slate, 'LineStyle', ':', 'LineWidth', 1.5, 'DisplayName', 'Pure P (Smith=0) \mu-LB');
yline(1.0, ':', 'Color', c_purple, 'LineWidth', 1.2, 'DisplayName', 'Robustness Limit (\mu = 1.0)');
ylabel('\mu Robust Stability Margin', 'FontSize', 10, 'FontWeight', 'bold', 'Color', c_purple);
ylim([0, 2.8]);
ax2.YAxis(2).Color = c_purple;

xline(kp_pan,  '--', 'Color', c_teal,   'LineWidth', 1.6, 'HandleVisibility', 'off');
xline(kp_tilt, ':',  'Color', c_purple, 'LineWidth', 1.6, 'HandleVisibility', 'off');
text(kp_pan - 0.005, 0.24, sprintf('Pan+Smith %.4f\n(\\mu=%.2f, %d/27)', kp_pan, sm_pan_smith.LowerBound, stab27_pan_smith), ...
    'Color', c_teal, 'FontSize', 7.4, 'FontWeight', 'bold', 'HorizontalAlignment', 'right', 'BackgroundColor', [1 1 1], 'Margin', 1);
text(kp_tilt - 0.005, 0.24, sprintf('Tilt+Smith %.4f\n(\\mu=%.2f, %d/27)', kp_tilt, sm_tilt_smith.LowerBound, stab27_tilt_smith), ...
    'Color', c_purple, 'FontSize', 7.4, 'FontWeight', 'bold', 'HorizontalAlignment', 'right', 'BackgroundColor', [1 1 1], 'Margin', 1);
grid on; box on;
xlim([0.05, 0.38]);
xlabel('Discrete Proportional Gain K_p (deg/frame)', 'FontSize', 10, 'FontWeight', 'bold');
title('Panel 2: +Smith Disk Margin & \mu-Stability Across K, \tau, Delay', 'FontSize', 10.3, 'FontWeight', 'bold');
legend('Location', 'northeast', 'FontSize', 6.8);

% Panel 3: 27-Corner Parametric Uncertainty Bode Envelope (Pan & Tilt)
ax3 = subplot(2, 2, 3);
mag_env = 20 * log10(abs(L_corners_resp));
mag_min = min(mag_env, [], 1);
mag_max = max(mag_env, [], 1);
L_pan_nom_dB  = 20 * log10(abs(kp_pan  * H_ema_resp .* G_nom_resp));
L_tilt_nom_dB = 20 * log10(abs(kp_tilt * H_ema_resp .* G_nom_resp));

fill([w_grid, fliplr(w_grid)], [mag_max, fliplr(mag_min)], c_navy, ...
    'FaceAlpha', 0.18, 'EdgeColor', 'none', 'DisplayName', '27-Corner Uncertainty Envelope (Pan)'); hold on;
semilogx(w_grid, L_pan_nom_dB,  'Color', c_navy,   'LineWidth', 2.0, 'DisplayName', sprintf('|L_{Pan}(z)| (Kp=%.4f)', kp_pan));
semilogx(w_grid, L_tilt_nom_dB, 'Color', c_purple, 'LineStyle', '--', 'LineWidth', 1.8, 'DisplayName', sprintf('|L_{Tilt}(z)| (Kp=%.4f)', kp_tilt));
semilogx(w_grid, 20*log10(abs(reshape(freqresp(L_smith_pan, w_grid), 1, []))), 'Color', c_teal, 'LineStyle', '-.', 'LineWidth', 1.6, 'DisplayName', '|L_{Pan+Smith}(z)|');
yline(0, 'k--', 'LineWidth', 1.0, 'HandleVisibility', 'off');
set(ax3, 'XScale', 'log');
grid on; box on;
xlim([0.2, w_nyq]); ylim([-40, 30]);
xlabel('Frequency \omega (rad/s)', 'FontSize', 10, 'FontWeight', 'bold');
ylabel('Open-Loop Magnitude (dB)', 'FontSize', 10, 'FontWeight', 'bold');
title('Panel 3: 27-Corner Plant Uncertainty Envelope (K\in[0.85,1.15], \tau\in[20,50]ms, d\in[2,4])', ...
    'FontSize', 10.0, 'FontWeight', 'bold');
legend('Location', 'northeast', 'FontSize', 7.6);

% Panel 4: Exact Z-Plane Closed-Loop Pole Map (Pan & Tilt)
ax4 = subplot(2, 2, 4);
ang_uc = linspace(0, 2*pi, 400);
plot(cos(ang_uc), sin(ang_uc), 'k--', 'LineWidth', 1.3, 'DisplayName', 'Unit Circle |z| = 1'); hold on;
p_pan   = pole(T_pure_p);
p_tilt  = pole(T_pure_t);
p_smith = pole(T_smith_p);
p_aggr  = pole(feedback(absorbDelay(0.35 * H_ema * G_d_nom), 1));
C_pi_d  = kp_pan + (2.5 * Ts^2) / (1 - z^(-1));
p_pi    = pole(feedback(absorbDelay(C_pi_d * H_ema * G_d_nom), 1));

plot(real(p_pan),   imag(p_pan),   'o', 'Color', c_navy,   'MarkerFaceColor', c_navy,   'MarkerSize', 7,   'DisplayName', sprintf('Pan Pure P %.4f (max|z|=%.3f)', kp_pan, max(abs(p_pan))));
plot(real(p_tilt),  imag(p_tilt),  'd', 'Color', c_purple, 'MarkerFaceColor', c_purple, 'MarkerSize', 6.5, 'DisplayName', sprintf('Tilt Pure P %.4f (max|z|=%.3f)', kp_tilt, max(abs(p_tilt))));
plot(real(p_smith), imag(p_smith), 's', 'Color', c_teal,   'MarkerFaceColor', c_teal,   'MarkerSize', 6,   'DisplayName', sprintf('Pan+Smith %.4f (max|z|=%.3f)', kp_pan, max(abs(p_smith))));
plot(real(p_aggr),  imag(p_aggr),  '^', 'Color', c_amber,  'MarkerFaceColor', c_amber,  'MarkerSize', 6.5, 'DisplayName', sprintf('Kp=0.35 (max|z|=%.3f)', max(abs(p_aggr))));
plot(real(p_pi),    imag(p_pi),    'x', 'Color', c_crim,   'LineWidth', 1.8, 'MarkerSize', 8, 'DisplayName', sprintf('PI Ki=2.5 (max|z|=%.3f)', max(abs(p_pi))));
axis equal; grid on; box on;
xlim([-1.15, 1.15]); ylim([-1.15, 1.15]);
xlabel('Real(z)', 'FontSize', 10, 'FontWeight', 'bold');
ylabel('Imag(z)', 'FontSize', 10, 'FontWeight', 'bold');
title('Panel 4: Exact Z-Plane Closed-Loop Poles (Pan & Tilt)', 'FontSize', 10.5, 'FontWeight', 'bold');
legend('Location', 'southwest', 'FontSize', 7.2);

sgtitle(sprintf('Turret FCS — Dual-Axis Exact Z-Domain & Robust Control Analysis (T_s = 33.3 ms)\n[Pan+Smith Kp=%.4f (DGM=%.2f dB, \\mu=%.2f, %d/27) | Tilt+Smith Kp=%.4f (DGM=%.2f dB, \\mu=%.2f, %d/27)]', ...
    kp_pan, 20*log10(dm_pan_smith.GainMargin(2)), sm_pan_smith.LowerBound, stab27_pan_smith, ...
    kp_tilt, 20*log10(dm_tilt_smith.GainMargin(2)), sm_tilt_smith.LowerBound, stab27_tilt_smith), ...
    'FontSize', 10.8, 'FontWeight', 'bold', 'Color', [0.05 0.05 0.05]);

fig4_path = fullfile(fig_dir, 'matlab_fig4_robust_zdomain_sensitivity.png');
exportgraphics(fig4, fig4_path, 'Resolution', 300, 'BackgroundColor', 'white');
close(fig4);
fprintf('>>> Saved 300 DPI Robust & Z-Domain Figure: %s\n', fig4_path);

% ------------------------------------------------------------------------------
% 5. DESCRIBING FUNCTION LIMIT-CYCLE ANALYSIS & NONLINEAR SWEEP (PAN & TILT)
% ------------------------------------------------------------------------------
h_bl = backlash_deg / 2.0;    % 0.805 deg half-backlash

A_bl = linspace(h_bl * 1.01, 12.0, 600);
ratio_bl = min(1.0, max(-1.0, 1.0 - 2.0 * h_bl ./ A_bl));
re_bl = (1.0 / pi) * (pi / 2.0 + asin(ratio_bl) + 2.0 * ratio_bl .* sqrt(max(0.0, (h_bl ./ A_bl) .* (1.0 - h_bl ./ A_bl))));
im_bl = -(4.0 * h_bl * (A_bl - h_bl)) ./ (pi * A_bl.^2);
N_bl = re_bl + 1j * im_bl;
inv_N_bl = -1.0 ./ N_bl;

inv_N_pan  = calc_cascaded_inv_N(h_bl, deadband_pan);
inv_N_tilt = calc_cascaded_inv_N(h_bl, deadband_tilt);

L_pan_d        = reshape(freqresp(L_pure_pan, w_grid), 1, []);
L_tilt_d       = reshape(freqresp(L_pure_tilt, w_grid), 1, []);
L_pan_smith_d  = reshape(freqresp(L_smith_pan, w_grid), 1, []);
L_tilt_smith_d = reshape(freqresp(L_smith_tilt, w_grid), 1, []);
L_hi_d         = reshape(freqresp(absorbDelay(0.32 * H_ema * G_d_nom), w_grid), 1, []);

kp_nl = linspace(0.08, 0.38, 16);
rms_no_db    = zeros(size(kp_nl));  flip_no_db    = zeros(size(kp_nl));
rms_pan_db   = zeros(size(kp_nl));  flip_pan_db   = zeros(size(kp_nl));
rms_tilt_db  = zeros(size(kp_nl));  flip_tilt_db  = zeros(size(kp_nl));

for i = 1:length(kp_nl)
    [rms_no_db(i),   flip_no_db(i)]   = sim_nonlinear_limit_cycle(kp_nl(i), 0.0,           tau_nom, theta_nom, backlash_deg, alpha_ema, 0.0);
    [rms_pan_db(i),  flip_pan_db(i)]  = sim_nonlinear_limit_cycle(kp_nl(i), deadband_pan,  tau_nom, theta_nom, backlash_deg, alpha_ema, in_flight_damping);
    [rms_tilt_db(i), flip_tilt_db(i)] = sim_nonlinear_limit_cycle(kp_nl(i), deadband_tilt, tau_nom, theta_nom, backlash_deg, alpha_ema, in_flight_damping);
end

[rms_pan_op,  flip_pan_op]  = sim_nonlinear_limit_cycle(kp_pan,  deadband_pan,  tau_nom, theta_nom, backlash_deg, alpha_ema, in_flight_damping);
[rms_tilt_op, flip_tilt_op] = sim_nonlinear_limit_cycle(kp_tilt, deadband_tilt, tau_nom, theta_nom, backlash_deg, alpha_ema, in_flight_damping);
fprintf('--- 3) DUAL-AXIS DESCRIBING FUNCTION & LIMIT-CYCLE VERIFICATION ---\n');
fprintf('  * Pan+Smith  (Kp=%.4f, DB=±%.4f°, damp=%.4f): SS RMS = %.3f deg, Flips = %.2f flips/s\n', kp_pan,  deadband_pan,  in_flight_damping, rms_pan_op,  flip_pan_op);
fprintf('  * Tilt+Smith (Kp=%.4f, DB=±%.4f°, damp=%.4f): SS RMS = %.3f deg, Flips = %.2f flips/s\n\n', kp_tilt, deadband_tilt, in_flight_damping, rms_tilt_op, flip_tilt_op);

fig5 = figure('Name', 'Turret FCS - Dual-Axis Describing Function Limit Cycle Proof', ...
    'Units', 'pixels', 'Position', [100, 120, 1260, 560], 'Color', [1 1 1]);

ax5_1 = subplot(1, 2, 1);
plot(real(L_pan_smith_d),  imag(L_pan_smith_d),  'Color', c_navy,   'LineWidth', 2.0, 'DisplayName', sprintf('L_{Pan+Smith}(e^{jω T_s}) Kp=%.4f', kp_pan)); hold on;
plot(real(L_tilt_smith_d), imag(L_tilt_smith_d), 'Color', c_purple, 'LineStyle', '-.', 'LineWidth', 1.8, 'DisplayName', sprintf('L_{Tilt+Smith}(e^{jω T_s}) Kp=%.4f', kp_tilt));
plot(real(L_pan_d),        imag(L_pan_d),        'Color', c_slate,  'LineStyle', ':', 'LineWidth', 1.3, 'DisplayName', sprintf('L_{Pan}(e^{jω T_s}) Pure P (Smith=0)', kp_pan));
plot(real(L_hi_d),         imag(L_hi_d),         'Color', c_amber,  'LineStyle', '--', 'LineWidth', 1.6, 'DisplayName', 'L(e^{jω T_s}) High Kp=0.32 (Smith=0)');
plot(real(inv_N_bl), imag(inv_N_bl), 'Color', c_crim,   'LineWidth', 2.0, 'DisplayName', '-1/N_{bl}(A) (1.61° Pure Backlash)');
plot(real(inv_N_pan),  imag(inv_N_pan),  'Color', c_teal, 'LineStyle', '-.', 'LineWidth', 1.9, 'DisplayName', sprintf('-1/(N_{db}·N_{bl}) Pan (±%.2f°)', deadband_pan));
plot(real(inv_N_tilt), imag(inv_N_tilt), 'Color', [0.2 0.6 0.2], 'LineStyle', ':', 'LineWidth', 1.9, 'DisplayName', sprintf('-1/(N_{db}·N_{bl}) Tilt (±%.2f°)', deadband_tilt));
plot(-1, 0, '+k', 'MarkerSize', 11, 'LineWidth', 2.0, 'DisplayName', '(-1, j0) Critical Point');
grid on; box on;
xlim([-3.5, 0.8]); ylim([-2.2, 0.6]);
xlabel('Real Axis', 'FontSize', 10, 'FontWeight', 'bold');
ylabel('Imaginary Axis', 'FontSize', 10, 'FontWeight', 'bold');
title('Panel 1: Nyquist Plane & Describing Function -1/N(A) (+Smith vs Pure P)', 'FontSize', 10.0, 'FontWeight', 'bold');
legend('Location', 'southwest', 'FontSize', 7.0);

ax5_2 = subplot(1, 2, 2);
yyaxis left;
plot(kp_nl, rms_no_db,   '-o', 'Color', c_crim,   'LineWidth', 1.8, 'MarkerSize', 4.5, 'DisplayName', 'No Deadband (Smith=0) RMS'); hold on;
plot(kp_nl, rms_pan_db,  '-s', 'Color', c_teal,   'LineWidth', 1.9, 'MarkerSize', 4.5, 'DisplayName', sprintf('Pan +Smith Soft DB ±%.2f° RMS', deadband_pan));
plot(kp_nl, rms_tilt_db, '-d', 'Color', c_purple, 'LineWidth', 1.7, 'MarkerSize', 4.5, 'DisplayName', sprintf('Tilt +Smith Soft DB ±%.2f° RMS', deadband_tilt));
ylabel('Steady-State Oscillation RMS (deg)', 'FontSize', 10, 'FontWeight', 'bold', 'Color', c_navy);
ylim([0, max(max(rms_no_db), 1.2) * 1.15]);
ax5_2.YAxis(1).Color = c_navy;

yyaxis right;
plot(kp_nl, flip_no_db,  '--^', 'Color', c_amber, 'LineWidth', 1.5, 'MarkerSize', 4.5, 'DisplayName', 'No Deadband Flips/s');
plot(kp_nl, flip_pan_db, '--v', 'Color', c_navy,  'LineWidth', 1.4, 'MarkerSize', 4.0, 'DisplayName', 'Pan/Tilt +Smith Soft DB Flips/s');
ylabel('Command Reversal Rate (flips/s)', 'FontSize', 10, 'FontWeight', 'bold', 'Color', c_purple);
y_flip_top = max(max(flip_no_db), 5) * 1.38;
ylim([0, y_flip_top]);
ax5_2.YAxis(2).Color = c_purple;

xline(kp_pan,  '--', 'Color', c_teal,   'LineWidth', 1.5, 'HandleVisibility', 'off');
xline(kp_tilt, ':',  'Color', c_purple, 'LineWidth', 1.5, 'HandleVisibility', 'off');
text(kp_pan - 0.004, y_flip_top * 0.42, sprintf('Pan %.4f\n(%.1f flips/s)', kp_pan, flip_pan_op), ...
    'Color', c_teal, 'FontSize', 7.6, 'FontWeight', 'bold', 'HorizontalAlignment', 'right');
text(kp_tilt + 0.004, y_flip_top * 0.62, sprintf('Tilt %.4f\n(%.1f flips/s)', kp_tilt, flip_tilt_op), ...
    'Color', c_purple, 'FontSize', 7.6, 'FontWeight', 'bold', 'HorizontalAlignment', 'left');
grid on; box on;
xlim([0.08, 0.38]);
xlabel('Discrete Proportional Gain K_p (deg/frame)', 'FontSize', 10, 'FontWeight', 'bold');
title('Panel 2: Dual-Axis Nonlinear Limit-Cycle Verification (+Smith)', 'FontSize', 10.3, 'FontWeight', 'bold');
legend('Location', 'northwest', 'FontSize', 6.8, 'NumColumns', 2);

sgtitle(sprintf('Turret FCS — Dual-Axis Describing Function Limit-Cycle Elimination (Pan ±%.2f° / Tilt ±%.2f°)', ...
    deadband_pan, deadband_tilt), 'FontSize', 11.6, 'FontWeight', 'bold', 'Color', [0.05 0.05 0.05]);

fig5_path = fullfile(fig_dir, 'matlab_fig5_describing_function_limit_cycle.png');
exportgraphics(fig5, fig5_path, 'Resolution', 300, 'BackgroundColor', 'white');
close(fig5);
fprintf('>>> Saved 300 DPI Describing Function Figure: %s\n\n', fig5_path);

fprintf('====================================================================\n');
fprintf('  MODULE A (DUAL-AXIS PAN & TILT) COMPLETED SUCCESSFULLY!\n');
fprintf('====================================================================\n');

% ==============================================================================
% LOCAL HELPER FUNCTIONS
% ==============================================================================
function inv_N = calc_cascaded_inv_N(h_bl, d_db)
    A = linspace(max(h_bl, d_db) * 1.03, 12.0, 600);
    N_db = 1.0 - (2.0 / pi) * (asin(d_db ./ A) + (d_db ./ A) .* sqrt(max(0.0, 1.0 - (d_db ./ A).^2)));
    rc = min(1.0, max(-1.0, 1.0 - 2.0 * h_bl ./ A));
    re_c = (1.0 / pi) * (pi / 2.0 + asin(rc) + 2.0 * rc .* sqrt(max(0.0, (h_bl ./ A) .* (1.0 - h_bl ./ A))));
    im_c = -(4.0 * h_bl * (A - h_bl)) ./ (pi * A.^2);
    inv_N = -1.0 ./ (N_db .* (re_c + 1j * im_c));
end

function [ss_rms, flip_rate] = sim_nonlinear_limit_cycle(Kp_frame, db, tau, theta, backlash, alpha_ema, damp)
    if nargin < 7, damp = 0.0; end
    dt = 0.001;
    t = 0:dt:4.0;
    frame_steps = max(1, round((1.0 / 30.0) / dt));
    delay_steps = max(1, round(theta / dt));
    quant = 0.10;
    alpha_servo = exp(-dt / tau);
    rng(7);
    noise = 0.15 * randn(size(t));

    init_err = 4.0;
    pos = 0.0; lag = 0.0; cmd_tot = 0.0; residue = 0.0;
    ema_err = init_err; has_ema = false;
    h_cmds = [0.0, 0.0, 0.0];

    err_hist = zeros(size(t));
    frame_cmds = [];
    for k = 1:length(t)
        err_true = init_err - pos;
        err_hist(k) = err_true;
        idx_d = max(1, k - delay_steps);
        meas_err = err_hist(idx_d) + noise(idx_d);
        if mod(k - 1, frame_steps) == 0
            if ~has_ema
                ema_err = meas_err; has_ema = true;
            else
                ema_err = alpha_ema * meas_err + (1.0 - alpha_ema) * ema_err;
            end
            e_comp = ema_err;
            if damp > 0.0
                inf_step = damp * (h_cmds(1) + 0.85 * h_cmds(2) + 0.65 * h_cmds(3));
                if e_comp * inf_step > 0.0
                    e_comp = sign(e_comp) * max(0.0, abs(e_comp) - abs(inf_step));
                end
            end
            if abs(e_comp) <= db
                eff_e = 0.0;
            else
                eff_e = sign(e_comp) * (abs(e_comp) - db);
            end
            step_c = max(-1.5, min(1.5, Kp_frame * eff_e));
            h_cmds = [step_c, h_cmds(1), h_cmds(2)];
            frame_cmds(end+1) = step_c; %#ok<AGROW>
            if abs(step_c) < 1e-6
                residue = 0.0; q_step = 0.0;
            else
                tot = step_c + residue;
                q_step = round(tot / quant) * quant;
                residue = tot - q_step;
            end
            cmd_tot = cmd_tot + q_step;
        end
        lag = alpha_servo * lag + (1.0 - alpha_servo) * cmd_tot;
        if lag > pos + backlash / 2.0
            pos = lag - backlash / 2.0;
        elseif lag < pos - backlash / 2.0
            pos = lag + backlash / 2.0;
        end
    end

    ss_mask = t >= 1.5;
    err_ss = err_hist(ss_mask);
    ss_rms = sqrt(mean((err_ss - mean(err_ss)).^2));
    n_start = round(1.5 * 30);
    fc_ss = frame_cmds(min(end, n_start):end);
    nz = fc_ss(abs(fc_ss) > 0.015);
    if length(nz) >= 2
        flip_rate = sum(diff(sign(nz)) ~= 0) / 2.5;
    else
        flip_rate = 0.0;
    end
end
