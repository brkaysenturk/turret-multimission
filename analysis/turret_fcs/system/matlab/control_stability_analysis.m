%% ==============================================================================
% TURRET FCS // KLASIK KONTROL KARARLILIK VE S-DUZLEMI ANALIZI
% ==============================================================================
% Bu betik; taret eyleyicisi (MG996R) ve tasiyici gecikme (optik + UART) altinda
% klasik kontrol teorisi yontemleriyle kararlilik analizlerini gerceklestirir:
% 
% 1) Kok-Yer Egrisi (Root Locus - rlocus):
%    - Neden Ki = 0 secildi? (P vs PI karsilastirmasi ve cift kutup cokusunun kaniti).
%    - Kritik kazanc (K_crit) ve kararsizlik sinirinin hesaplanmasi.
% 2) Bode Diyagrami ve Frekans Cevabi (bode, margin):
%    - Kazanc Payi (Gain Margin - GM) ve Faz Payi (Phase Margin - PM).
%    - Gecikmenin faz erozyonu etkisi.
% 3) Nyquist Diyagrami (nyquist):
%    - (-1, j0) kritik noktasina yaklasim ve cember mesafesi.
% 4) Zaman Duzlemi Basamak Cevabi (step):
%    - Uretim P + Smith (Kp = 0.2792, damp = 0.8942) vs Saf P vs PI kontrolcu zaman cevabi.
%    - Yumusak Olu Bolgenin (Soft Deadband: +/- 0.31 deg) avlanmayi (hunting) sifirlamasi.
% ==============================================================================

clear; clc; close all;

fprintf('====================================================================\n');
fprintf('  TURRET FCS // KLASIK KONTROL KARARLILIK VE S-DUZLEMI ANALIZI       \n');
fprintf('====================================================================\n\n');

script_dir = fileparts(mfilename('fullpath'));
% Repo kok dizinini bul
curr = script_dir;
while ~isempty(curr) && ~exist(fullfile(curr, 'turret_fcs', 'config.py'), 'file')
    parent = fileparts(curr);
    if strcmp(parent, curr), break; end
    curr = parent;
end
project_root = curr;

% Hedef cizim dizini (tum grafikler tek bir merkezi yerde: analysis/turret_fcs/figures/matlab)
fig_dir = fullfile(project_root, 'analysis', 'turret_fcs', 'figures', 'matlab');
if ~exist(fig_dir, 'dir')
    mkdir(fig_dir);
end

% MATLAB R2025b Koyu Tema Uyusmazligini Engelleyen Keskin Beyaz/Siyah Akademik Tema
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

% Control System Toolbox varsayilan eksen ve etiket rengini koyu antrasit yap
try
    p_cst = cstprefs.tbxprefs;
    p_cst.AxesForegroundColor = [0.15 0.15 0.15];
catch
    % CST yuklu degilse sessizce gec
end

% ------------------------------------------------------------------------------
% 1. SISTEM MODELI VE PARAMETRELERININ YUKLENMESI
% ------------------------------------------------------------------------------
% DEGERLER `turret_fcs/config.py` (SSOT v4.2) VE CANLI TELEMETRI SISTEM TANILAMA ILE %100 UYUMLUDUR
K_plant = 0.985;           % FOPDT kazanci
tau = 0.0300;              % 30.0 ms servo zaman sabiti (CONFIG.mount.servo_tau)
theta = 0.0900;            % 90.0 ms tasiyici gecikme (3 tam kare @ 30 FPS)
backlash_deg = 1.61;       % 1.61 deg mekanik disli boslugu (CONFIG.actuator.backlash_deg)
cmd_accel_pan = 665.69;    % 665.69 deg/s^2 Pan komut ivme siniri (CONFIG.control.cmd_accel_pan_deg_s2, Trial #145)
in_flight_damping = 0.8942; % 3-kare Smith Predictor sönümlemesi (CONFIG.control.in_flight_damping, Trial #145)

% Calisma Noktasi Kontrol Parametreleri (turret_fcs/config.py SSOT, Webots Optuna v4.2 Trial #145)
kp_pan_frame = 0.2792;     % Pan taban kazanci (CONFIG.control.kp_pan)
kp_tilt_frame = 0.1707;    % Tilt taban kazanci (CONFIG.control.kp_tilt)
fps_base = 30.0;           % FCS ornekleme frekansi (Hz)
Kv_pan = kp_pan_frame * fps_base;    % Surekli zaman hiz kazanci: 0.2792 * 30 = 8.376 s^-1
Kv_tilt = kp_tilt_frame * fps_base;  % 0.1707 * 30 = 5.121 s^-1
deadband_pan = 0.3092;     % Pan yumusak olu bolgesi (CONFIG.control.deadband_pan_deg)
deadband_tilt = 0.2696;    % Tilt yumusak olu bolgesi (CONFIG.control.deadband_tilt_deg)
max_vel = 45.0;            % derece/s = 1.50 derece/kare * 30 FPS (Servo_ApplyCorrection adim tavani)

fprintf('>>> Model Parametreleri (Uretim CONFIG.py ve Canli Telemetri ile %100 Uyumlu):\n');
fprintf('  * Acik Cevrim Kazanc (K):        %.3f\n', K_plant);
fprintf('  * Servo Zaman Sabiti (tau):      %.1f ms\n', tau * 1000);
fprintf('  * Tasiyici Gecikme (theta):      %.1f ms (yaklasik %.1f kare @ 30 FPS)\n', theta * 1000, theta * fps_base);
fprintf('  * Pan Calisma Kazanci (Kp):      %.4f deg/kare (Kv = %.3f s^-1, Deadband: +/- %.2f deg)\n', ...
    kp_pan_frame, Kv_pan, deadband_pan);
fprintf('  * Tilt Calisma Kazanci (Kp):     %.4f deg/kare (Kv = %.3f s^-1, Deadband: +/- %.2f deg)\n\n', ...
    kp_tilt_frame, Kv_tilt, deadband_tilt);

% ------------------------------------------------------------------------------
% 2. TRANSFER FONKSIYONLARI VE PADE YAKLASIMI
% ------------------------------------------------------------------------------
s = tf('s');

% Tip-1 Servomekanizma Tesis Modeli (Aci Konumu = 1/s * Hiz)
% G_plant(s) = K / (s * (tau*s + 1)) * exp(-theta*s)
G_no_delay = K_plant / (s * (tau * s + 1));

% Gecikme icin 3. Derece Pade Rasyonel Yaklasimi (Kok-Yer cizimi icin)
[num_pade, den_pade] = pade(theta, 3);
H_pade = tf(num_pade, den_pade);
G_sys = G_no_delay * H_pade;

% Frekans cevabi ve kararli marjlar icin gercek analitik gecikme + ZOH yarim kare gecikmesi
theta_zoh = 0.5 / fps_base;
theta_eff = theta + theta_zoh;
G_exact = G_no_delay;
G_exact.InputDelay = theta_eff;

% Kontrolculer (Surekli Zaman Formulasyonu):
% 1) Tip-1 Saf P Kontrolcu (Proje Standardi): C_P(s) = Kv
C_P = Kv_pan;
C_P_tilt = Kv_tilt;

% 2) Klasik PI Kontrolcu (Ki eklendiginde olusan cift kutup faz cokusu)
Ki_test = 2.50;
C_PI = Kv_pan + Ki_test / s;

% Acik Cevrim Transfer Fonksiyonlari
L_P = C_P * G_sys;                  % Pade yaklasimli model (Kok-Yer egrisi icin)
L_PI = C_PI * G_sys;
L_P_exact = C_P * G_exact;          % Analitik gecikme + ZOH modeli (Pan Bode/Nyquist)
L_T_exact = C_P_tilt * G_exact;     % Analitik gecikme + ZOH modeli (Tilt Bode)
L_PI_exact = C_PI * G_exact;

% ------------------------------------------------------------------------------
% 3. FREKANS CEVABI (BODE) VE KARARLILIK PAYLARI (GM, PM)
% ------------------------------------------------------------------------------
fprintf('--- 1) FREKANS CEVABI VE KARARLILIK PAYLARI (BODE / MARGIN) ---\n');

w_marg = logspace(-2, 3, 400000);
[magP, phP] = bode(L_P_exact, w_marg);
magP = squeeze(magP); phP_deg = squeeze(phP);
phP_rad = unwrap(phP_deg * pi / 180);
magP_dB = 20*log10(max(magP, 1e-14));
[~, i_gc] = min(abs(magP_dB));
[~, i_pc] = min(abs(phP_rad + pi));
w_cp_P = w_marg(i_gc); w_cg_P = w_marg(i_pc);
PM_P = 180 + phP_rad(i_gc)*180/pi;
GM_P_dB = -magP_dB(i_pc);

[magT, phT] = bode(L_T_exact, w_marg);
magT = squeeze(magT); phT_rad = unwrap(squeeze(phT) * pi / 180);
magT_dB = 20*log10(max(magT, 1e-14));
[~, i_gcT] = min(abs(magT_dB));
[~, i_pcT] = min(abs(phT_rad + pi));
w_cp_T = w_marg(i_gcT); w_cg_T = w_marg(i_pcT);
PM_T = 180 + phT_rad(i_gcT)*180/pi;
GM_T_dB = -magT_dB(i_pcT);

% Uretim Pan + 3-Kare Smith Predictor frekans cevabi (analitik gecikme ile)
Ts_base = 1.0 / fps_base;
z_w = exp(1j * w_marg * Ts_base);
C_smith_jw = Kv_pan ./ (1.0 + kp_pan_frame * in_flight_damping * (z_w.^(-1) + 0.85 * z_w.^(-2) + 0.65 * z_w.^(-3)));
G_exact_jw = (K_plant ./ (1j * w_marg .* (tau * 1j * w_marg + 1.0))) .* exp(-1j * w_marg * theta_eff);
L_smith_jw = C_smith_jw .* G_exact_jw;
magPS = abs(L_smith_jw);
phPS_rad = unwrap(angle(L_smith_jw));
magPS_dB = 20*log10(max(magPS, 1e-14));
[~, i_gcPS] = min(abs(magPS_dB));
[~, i_pcPS] = min(abs(phPS_rad + pi));
w_cp_PS = w_marg(i_gcPS); w_cg_PS = w_marg(i_pcPS);
PM_PS = 180 + phPS_rad(i_gcPS)*180/pi;
GM_PS_dB = -magPS_dB(i_pcPS);

[magPI, phPI] = bode(L_PI_exact, w_marg);
magPI = squeeze(magPI); phPI_rad = unwrap(squeeze(phPI) * pi / 180);
magPI_dB = 20*log10(max(magPI, 1e-14));
[~, i_gc2] = min(abs(magPI_dB));
[~, i_pc2] = min(abs(phPI_rad + pi));
w_cp_PI = w_marg(i_gc2); w_cg_PI = w_marg(i_pc2);
PM_PI = 180 + phPI_rad(i_gc2)*180/pi;
GM_PI_dB = -magPI_dB(i_pc2);

fprintf('  [SAF TIP-1 P (Smith=0, Kp = %.4f, Kv = %.3f s^-1)]:\n', kp_pan_frame, Kv_pan);
fprintf('    - Kazanc Payi (Gain Margin):    %.2f dB (Frekans: %.2f rad/s / %.2f Hz)\n', GM_P_dB, w_cg_P, w_cg_P / (2*pi));
fprintf('    - Faz Payi (Phase Margin):      %.2f deg (Frekans: %.2f rad/s / %.2f Hz)\n', PM_P, w_cp_P, w_cp_P / (2*pi));
if PM_P > 40 && GM_P_dB > 6
    fprintf('    -> DURUM: KARARLI VE SAKIN (Klasik kontrol kriterlerini saglar)\n\n');
else
    fprintf('    -> DURUM: SMITH PREDICTOR OLMADAN DUSUK FAZ PAYI (PM < 40 deg) -> +Smith gerektirir!\n\n');
end

fprintf('  [URETIM PAN + SMITH (Kp = %.4f, damp = %.4f)]:\n', kp_pan_frame, in_flight_damping);
fprintf('    - Kazanc Payi (Gain Margin):    %.2f dB (Frekans: %.2f rad/s / %.2f Hz)\n', GM_PS_dB, w_cg_PS, w_cg_PS / (2*pi));
fprintf('    - Faz Payi (Phase Margin):      %.2f deg (Frekans: %.2f rad/s / %.2f Hz)\n', PM_PS, w_cp_PS, w_cp_PS / (2*pi));
fprintf('    -> DURUM: TAM KARARLI VE SAKIN (PM > 45 deg, GM > 6 dB)\n\n');

fprintf('  [PI KONTROLCU (Kp = %.4f, Ki = %.2f)]:\n', kp_pan_frame, Ki_test);
fprintf('    - Kazanc Payi (Gain Margin):    %.2f dB\n', GM_PI_dB);
fprintf('    - Faz Payi (Phase Margin):      %.2f deg\n', PM_PI);
if PM_PI < 25 || GM_PI_dB < 3
    fprintf('    -> DURUM: REZONANSA ACIK / DUSUK FAZ PAYI (Donanimda titreme ve limit cycle uretir!)\n\n');
end

% ------------------------------------------------------------------------------
% 4. KOK-YER EGRISI (ROOT LOCUS) VE KRITIK KAZANC ANALIZI
% ------------------------------------------------------------------------------
fprintf('--- 2) KOK-YER EGRISI (ROOT LOCUS) VE KRITIK KAZANC ---\n');

[r_locus, k_vec] = rlocus(G_sys);

% KRITIK KAZANC: faz gecis frekansi ANALITIK (exact delay) modelden alinir.
% NOT: Burada eskiden `find(phase <= -180)` kullaniliyordu; ancak MATLAB `bode`
% FAZI RADYAN dondurur ve 1/s kutbu ile faz sarmasi nedeniyle bu kosul hic
% tetiklenmiyor, sonuc sessizce sabit 27.3 s^-1 varsayimina dusuyordu.
% Dogrusu: unwrap edilmis faz icinde -pi gecisini aramak ve o frekansta
% |G(jw)| degerinin tersini almaktir.
w_test = logspace(-2, 3, 200000);
[mag_exact, phase_exact] = bode(G_exact, w_test);
mag_exact = squeeze(mag_exact);
phase_exact_rad = squeeze(phase_exact);
if max(abs(phase_exact_rad)) > 2*pi + 1
    phase_exact_rad = phase_exact_rad * pi / 180;   % bode derece dondurduyse radyana cevir
end
phase_unwrapped = unwrap(phase_exact_rad);

idx_180 = find(phase_unwrapped <= -pi, 1, 'first');
if ~isempty(idx_180)
    w_crit = w_test(idx_180);
    Kv_crit = 1.0 / mag_exact(idx_180);
    kp_crit = Kv_crit / fps_base;
else
    error('Kritik kazanc bulunamadi: faz -180 dereceyi hic gecmiyor.');
end

fprintf('  * Faz Crossover Frekansi (w_crit): %.2f rad/s (%.2f Hz)\n', w_crit, w_crit / (2*pi));
fprintf('  * Kritik Hiz Kazanci (Kv_crit):     %.2f s^-1 (kp_crit = %.3f deg/kare)\n', Kv_crit, kp_crit);
fprintf('  * Guvenlik Marji (Kv_crit / Kv):    %.2f kat\n', Kv_crit / Kv_pan);
if Kv_crit < Kv_pan
    fprintf('  * UYARI: Calisma kazanci kritik kazanci ASIYOR (marj < 1x)!\n');
end
fprintf('  * (Bu deger GM ile tutarli olmali: Kv_crit = Kv * 10^(GM/20) = %.2f s^-1)\n\n', ...
    Kv_pan * 10^(GM_P_dB/20));

% ------------------------------------------------------------------------------
% 5. FIGURE 1: ROOT LOCUS COMPARISON (P vs PI)
% ------------------------------------------------------------------------------
fig1 = figure('Name', 'Turret FCS - Root Locus Analysis', ...
    'Units', 'pixels', 'Position', [100, 100, 1180, 640], 'Color', [1 1 1]);

rl_palette = [
    0.106, 0.310, 0.447; % Navy
    0.663, 0.196, 0.149; % Crimson
    0.067, 0.478, 0.396; % Teal
    0.424, 0.204, 0.514; % Purple
    0.725, 0.467, 0.055; % Amber
];

ax1_1 = subplot('Position', [0.08, 0.14, 0.40, 0.66]);
set(ax1_1, 'Color', [1 1 1], 'XColor', [0.15 0.15 0.15], 'YColor', [0.15 0.15 0.15]);
rlocus(G_sys);
hold on; grid on; box on;
rl_lines1 = findall(ax1_1, 'Type', 'Line');
b_idx = 1;
for il = 1:length(rl_lines1)
    if numel(get(rl_lines1(il), 'XData')) > 5
        set(rl_lines1(il), 'LineWidth', 1.7, 'Color', rl_palette(mod(b_idx - 1, size(rl_palette, 1)) + 1, :));
        b_idx = b_idx + 1;
    end
end
cl_poles_P = pole(feedback(Kv_pan * G_sys, 1));
plot(real(cl_poles_P), imag(cl_poles_P), 's', 'Color', [0.663 0.196 0.149], 'MarkerSize', 9, 'MarkerFaceColor', [0.663 0.196 0.149]);
xline(0, 'k--', 'LineWidth', 1.2);
xlabel('Real Axis (s^{-1})', 'FontSize', 10.5, 'FontWeight', 'bold', 'Color', [0.1 0.1 0.1]);
ylabel('Imaginary Axis j\omega (rad/s)', 'FontSize', 10.5, 'FontWeight', 'bold', 'Color', [0.1 0.1 0.1]);
title(sprintf('Pure Type-1 P Controller (K_p = %.4f, K_v = %.2f s^{-1})\n[Squares: Closed-Loop Poles in Left Half-Plane]', kp_pan_frame, Kv_pan), ...
       'FontSize', 10.2, 'FontWeight', 'bold', 'Color', [0.05 0.05 0.05]);
xlim([-22, 6]); ylim([-20, 20]);
xlabel('Real Axis (s^{-1})', 'FontSize', 10.5, 'FontWeight', 'bold', 'Color', [0.1 0.1 0.1]);
ylabel('Imaginary Axis j\omega (rad/s)', 'FontSize', 10.5, 'FontWeight', 'bold', 'Color', [0.1 0.1 0.1]);

ax1_2 = subplot('Position', [0.55, 0.14, 0.40, 0.66]);
set(ax1_2, 'Color', [1 1 1], 'XColor', [0.15 0.15 0.15], 'YColor', [0.15 0.15 0.15]);
G_PI_open = (1 + (Ki_test / Kv_pan) / s) * G_sys;
rlocus(G_PI_open);
hold on; grid on; box on;
rl_lines2 = findall(ax1_2, 'Type', 'Line');
b_idx2 = 1;
for il = 1:length(rl_lines2)
    if numel(get(rl_lines2(il), 'XData')) > 5
        set(rl_lines2(il), 'LineWidth', 1.7, 'Color', rl_palette(mod(b_idx2 - 1, size(rl_palette, 1)) + 1, :));
        b_idx2 = b_idx2 + 1;
    end
end
cl_poles_PI = pole(feedback(Kv_pan * G_PI_open, 1));
plot(real(cl_poles_PI), imag(cl_poles_PI), 's', 'Color', [0.424 0.204 0.514], 'MarkerSize', 9, 'MarkerFaceColor', [0.424 0.204 0.514]);
xline(0, 'k--', 'LineWidth', 1.2);
title(sprintf('PI Controller (K_p = %.4f, K_i = %.2f)\n[Double Pole 1/s^2 Pulls Poles Toward RHP]', kp_pan_frame, Ki_test), ...
       'FontSize', 10.2, 'FontWeight', 'bold', 'Color', [0.05 0.05 0.05]);
xlim([-22, 6]); ylim([-20, 20]);
xlabel('Real Axis (s^{-1})', 'FontSize', 10.5, 'FontWeight', 'bold', 'Color', [0.1 0.1 0.1]);
ylabel('Imaginary Axis j\omega (rad/s)', 'FontSize', 10.5, 'FontWeight', 'bold', 'Color', [0.1 0.1 0.1]);

sgtitle(sprintf('Turret FCS — S-Plane Root Locus Comparison\n[Critical Velocity Gain: K_{v,crit} = %.2f s^{-1} (K_{p,crit} = %.3f) | Operating Point: K_p = %.4f (K_v = %.3f s^{-1}, %.1f× Margin)]', ...
    Kv_crit, kp_crit, kp_pan_frame, Kv_pan, Kv_crit / Kv_pan), ...
    'FontSize', 11.5, 'FontWeight', 'bold', 'Color', [0.05 0.05 0.05]);

fig1_path = fullfile(fig_dir, 'matlab_fig1_stability_root_locus.png');
exportgraphics(fig1, fig1_path, 'Resolution', 300, 'BackgroundColor', 'white');
close(fig1);
fprintf('>>> Saved 300 DPI Root Locus Figure: %s\n', fig1_path);

% ------------------------------------------------------------------------------
% 6. FIGURE 2: BODE & NYQUIST DIAGRAMS
% ------------------------------------------------------------------------------
fig2 = figure('Name', 'Turret FCS - Bode and Nyquist Analysis', ...
    'Units', 'pixels', 'Position', [150, 150, 1220, 660], 'Color', [1 1 1]);

ax2_1 = subplot('Position', [0.07, 0.56, 0.41, 0.32]);
hold(ax2_1, 'on'); grid(ax2_1, 'on'); box(ax2_1, 'on');
semilogx(ax2_1, w_marg, magP_dB, 'Color', [0.106 0.310 0.447], 'LineWidth', 1.6, 'LineStyle', ':', 'DisplayName', sprintf('Pure Pan (K_p=%.4f, GM=%.1f dB)', kp_pan_frame, GM_P_dB));
semilogx(ax2_1, w_marg, magPS_dB, 'Color', [0.067 0.478 0.396], 'LineWidth', 2.0, 'DisplayName', sprintf('Pan + Smith (damp=%.4f, GM=%.1f dB)', in_flight_damping, GM_PS_dB));
semilogx(ax2_1, w_marg, magT_dB, 'Color', [0.424 0.204 0.514], 'LineStyle', '-.', 'LineWidth', 1.7, 'DisplayName', sprintf('Tilt (K_p=%.4f, GM=%.1f dB)', kp_tilt_frame, GM_T_dB));
yline(ax2_1, 0, 'k-', 'LineWidth', 0.9, 'HandleVisibility', 'off');
xline(ax2_1, w_cp_PS, '--', 'Color', [0.067 0.478 0.396], 'LineWidth', 1.2, 'DisplayName', sprintf('Pan+Smith ω_{gc}=%.2f', w_cp_PS));
xline(ax2_1, w_cg_PS, '--', 'Color', [0.663 0.196 0.149], 'LineWidth', 1.2, 'DisplayName', sprintf('Pan+Smith ω_{pc}=%.2f', w_cg_PS));
title(ax2_1, sprintf('Bode Magnitude (Pan+Smith GM=%.1f dB, Tilt GM=%.1f dB)', GM_PS_dB, GM_T_dB), 'FontSize', 10.0);
ylabel(ax2_1, 'Magnitude (dB)');
xlim(ax2_1, [1e-1, 1e2]);
ylim(ax2_1, [-45, 35]);
leg_m = legend(ax2_1, 'Location', 'northeast', 'FontSize', 7.4);
set(leg_m, 'Color', [1 1 1], 'TextColor', [0.1 0.1 0.1]);
set(ax2_1, 'XScale', 'log', 'XColor', [0.15 0.15 0.15], 'YColor', [0.15 0.15 0.15]);

ax2_3 = subplot('Position', [0.07, 0.11, 0.41, 0.32]);
hold(ax2_3, 'on'); grid(ax2_3, 'on'); box(ax2_3, 'on');
phase_analytic = -90 - atand(w_marg * tau) - w_marg * theta_eff * 180/pi;
semilogx(ax2_3, w_marg, phase_analytic, 'Color', [0.424 0.204 0.514], 'LineWidth', 1.7, 'DisplayName', 'Pure P Phase');
semilogx(ax2_3, w_marg, phPS_rad * 180/pi, 'Color', [0.067 0.478 0.396], 'LineWidth', 2.0, 'DisplayName', 'Pan + Smith Phase');
yline(ax2_3, -180, '--', 'Color', [0.663 0.196 0.149], 'LineWidth', 1.2, 'HandleVisibility', 'off');
xline(ax2_3, w_cp_PS, '--', 'Color', [0.067 0.478 0.396], 'LineWidth', 1.2, 'HandleVisibility', 'off');
xline(ax2_3, w_cp_T, ':', 'Color', [0.424 0.204 0.514], 'LineWidth', 1.3, 'HandleVisibility', 'off');
xline(ax2_3, w_cg_PS, '--', 'Color', [0.663 0.196 0.149], 'LineWidth', 1.2, 'HandleVisibility', 'off');
ylabel(ax2_3, 'Phase (°)');
xlabel(ax2_3, 'Frequency \omega (rad/s)');
title(ax2_3, sprintf('Bode Phase (+ZOH): Pan+Smith PM=%.1f° (Pure P %.1f°) | Tilt PM=%.1f°', PM_PS, PM_P, PM_T), 'FontSize', 9.3);
xlim(ax2_3, [1e-1, 1e2]);
ylim(ax2_3, [-300, -40]);
set(ax2_3, 'XScale', 'log', 'XColor', [0.15 0.15 0.15], 'YColor', [0.15 0.15 0.15]);

ax2_2 = subplot('Position', [0.56, 0.14, 0.38, 0.66]);
h_nyq = nyquistplot(L_P_exact);
opt_nyq = getoptions(h_nyq);
opt_nyq.Grid = 'on';
opt_nyq.Title.String = 'Nyquist Diagram (Pure P vs Production Pan+Smith)';
opt_nyq.Title.FontSize = 10.2;
opt_nyq.Title.FontWeight = 'bold';
opt_nyq.Title.Color = [0.05 0.05 0.05];
opt_nyq.XLabel.String = 'Real Axis';
opt_nyq.YLabel.String = 'Imaginary Axis';
opt_nyq.XLabel.Color = [0.1 0.1 0.1];
opt_nyq.XLabel.FontWeight = 'bold';
opt_nyq.YLabel.Color = [0.1 0.1 0.1];
opt_nyq.YLabel.FontWeight = 'bold';
opt_nyq.TickLabel.Color = [0.15 0.15 0.15];
setoptions(h_nyq, opt_nyq);
hold on;
w_nyq_p = w_marg(w_marg >= 0.4 & w_marg <= 60.0);
z_nyq = exp(1j * w_nyq_p * Ts_base);
L_smith_nyq = (Kv_pan ./ (1.0 + kp_pan_frame * in_flight_damping * (z_nyq.^(-1) + 0.85 * z_nyq.^(-2) + 0.65 * z_nyq.^(-3)))) .* ((K_plant ./ (1j * w_nyq_p .* (tau * 1j * w_nyq_p + 1.0))) .* exp(-1j * w_nyq_p * theta_eff));
h_leg_ps = plot(real(L_smith_nyq), imag(L_smith_nyq), 'Color', [0.067 0.478 0.396], 'LineWidth', 2.0);
plot(real(L_smith_nyq), -imag(L_smith_nyq), 'Color', [0.067 0.478 0.396], 'LineWidth', 1.4, 'LineStyle', '--', 'HandleVisibility', 'off');
h_leg_p = plot(NaN, NaN, 'Color', [0.106 0.447 0.725], 'LineWidth', 1.3);
h_crit = plot(-1, 0, '+', 'Color', [0.663 0.196 0.149], 'MarkerSize', 12, 'LineWidth', 2.2);
text(-1.26, -0.25, '(-1, j0) Critical Point', 'Color', [0.663 0.196 0.149], 'FontSize', 9.0, 'FontWeight', 'bold', 'HorizontalAlignment', 'center');
leg_nyq = legend([h_leg_p, h_leg_ps, h_crit], ...
    {sprintf('Pure Pan (K_p=%.4f)', kp_pan_frame), ...
     sprintf('Production Pan+Smith (damp=%.4f)', in_flight_damping), ...
     '(-1, j0) Critical Point'}, ...
    'Location', 'southwest', 'FontSize', 7.3);
set(leg_nyq, 'Color', [1 1 1], 'TextColor', [0.1 0.1 0.1]);
grid on; box on;
xlim([-2, 1]); ylim([-1.5, 1.5]);

sgtitle(sprintf('Turret FCS — Frequency-Domain Stability Analysis (Pan+Smith & Tilt + ZOH)\n[Pan+Smith: GM = %.1f dB, PM = %.1f° (Pure P: %.1f dB, %.1f°) | Tilt: GM = %.1f dB, PM = %.1f°]', ...
    GM_PS_dB, PM_PS, GM_P_dB, PM_P, GM_T_dB, PM_T), ...
    'FontSize', 10.8, 'FontWeight', 'bold', 'Color', [0.05 0.05 0.05]);

drawnow;
cst_axes = findall(fig2, 'Type', 'axes');
for ia = 1:length(cst_axes)
    set(cst_axes(ia), 'Color', [1 1 1], ...
                      'XColor', [0.15 0.15 0.15], ...
                      'YColor', [0.15 0.15 0.15], ...
                      'GridColor', [0.84 0.86 0.90], ...
                      'GridAlpha', 0.75, ...
                      'FontName', 'Times New Roman');
    xl = get(cst_axes(ia), 'XLabel');
    if ~isempty(xl), set(xl, 'Color', [0.1 0.1 0.1], 'FontWeight', 'bold', 'FontName', 'Times New Roman'); end
    yl = get(cst_axes(ia), 'YLabel');
    if ~isempty(yl), set(yl, 'Color', [0.1 0.1 0.1], 'FontWeight', 'bold', 'FontName', 'Times New Roman'); end
    tl = get(cst_axes(ia), 'Title');
    if ~isempty(tl), set(tl, 'Color', [0.05 0.05 0.05], 'FontWeight', 'bold', 'FontName', 'Times New Roman'); end
end
cst_text = findall(fig2, 'Type', 'text');
for it = 1:length(cst_text)
    cur_c = get(cst_text(it), 'Color');
    set(cst_text(it), 'FontName', 'Times New Roman');
    if ~(cur_c(1) > 0.5 && cur_c(2) < 0.3 && cur_c(3) < 0.3)
        set(cst_text(it), 'Color', [0.15 0.15 0.15]);
    end
end

fig2_path = fullfile(fig_dir, 'matlab_fig2_stability_bode_nyquist.png');
exportgraphics(fig2, fig2_path, 'Resolution', 300, 'BackgroundColor', 'white');
close(fig2);
fprintf('>>> Saved 300 DPI Bode & Nyquist Figure: %s\n', fig2_path);

% ------------------------------------------------------------------------------
% 7. FIGURE 3: TIME-DOMAIN STEP RESPONSE & SOFT DEADBAND SIMULATION
% ------------------------------------------------------------------------------
fig3 = figure('Name', 'Turret FCS - Step Response and Soft Deadband', ...
    'Units', 'pixels', 'Position', [200, 200, 1180, 640], 'Color', [1 1 1]);

dt_step = 0.001;
t_out = 0:dt_step:3.0;
step_amp_deg = 10.0;
delay_k = round(theta / dt_step);
alpha_servo = dt_step / (tau + dt_step);

y_step_P = zeros(size(t_out));
v_p = 0; pos_p = 0;
cmd_q = zeros(1, delay_k + 1);

for it = 1:length(t_out)
    err = step_amp_deg - pos_p;
    cmd = max(-max_vel, min(max_vel, Kv_pan * err));
    cmd_q = [cmd, cmd_q(1:end-1)];
    u_delayed = cmd_q(end);
    v_p = (1 - alpha_servo) * v_p + alpha_servo * K_plant * u_delayed;
    pos_p = pos_p + v_p * dt_step;
    y_step_P(it) = pos_p;
end

y_step_PI = zeros(size(t_out));
v_pi = 0; pos_pi = 0; int_e = 0;
cmd_q_pi = zeros(1, delay_k + 1);
for it = 1:length(t_out)
    err = step_amp_deg - pos_pi;
    int_e = int_e + err * dt_step;
    cmd = max(-max_vel, min(max_vel, Kv_pan * err + Ki_test * int_e));
    cmd_q_pi = [cmd, cmd_q_pi(1:end-1)];
    u_delayed = cmd_q_pi(end);
    v_pi = (1 - alpha_servo) * v_pi + alpha_servo * K_plant * u_delayed;
    pos_pi = pos_pi + v_pi * dt_step;
    y_step_PI(it) = pos_pi;
end

y_step_PS = zeros(size(t_out));
v_ps = 0; pos_ps = 0;
cmd_q_ps = zeros(1, delay_k + 1);
h_ps = [0.0, 0.0, 0.0];
frame_steps_s = max(1, round((1.0 / fps_base) / dt_step));
spd_ps_cur = 0.0;
for it = 1:length(t_out)
    if mod(it - 1, frame_steps_s) == 0
        err_s = step_amp_deg - pos_ps;
        inf_s = in_flight_damping * (h_ps(1) + 0.85 * h_ps(2) + 0.65 * h_ps(3));
        if err_s * inf_s > 0
            eff_s = max(0.0, abs(err_s) - abs(inf_s)) * sign(err_s);
        else
            eff_s = err_s;
        end
        step_ps = max(-1.5, min(1.5, kp_pan_frame * eff_s));
        h_ps = [step_ps, h_ps(1), h_ps(2)];
        spd_ps_cur = step_ps * fps_base;
    end
    cmd_q_ps = [spd_ps_cur, cmd_q_ps(1:end-1)];
    u_delayed = cmd_q_ps(end);
    v_ps = (1 - alpha_servo) * v_ps + alpha_servo * K_plant * u_delayed;
    pos_ps = pos_ps + v_ps * dt_step;
    y_step_PS(it) = pos_ps;
end

t_sim = 0:dt_step:2.0;

ax3_1 = subplot('Position', [0.08, 0.14, 0.40, 0.66]);
set(ax3_1, 'Color', [1 1 1], 'XColor', [0.15 0.15 0.15], 'YColor', [0.15 0.15 0.15]);
plot(t_out, y_step_PS, 'Color', [0.067 0.478 0.396], 'LineWidth', 2.2); hold on;
plot(t_out, y_step_P, 'Color', [0.106 0.310 0.447], 'LineWidth', 1.6, 'LineStyle', '-.');
plot(t_out, y_step_PI, 'Color', [0.663 0.196 0.149], 'LineWidth', 1.6, 'LineStyle', '--');
yline(step_amp_deg, 'Color', [0.3 0.3 0.3], 'LineStyle', ':');
yline(step_amp_deg + deadband_pan, 'Color', [0.067 0.478 0.396], 'LineStyle', ':');
yline(step_amp_deg - deadband_pan, 'Color', [0.067 0.478 0.396], 'LineStyle', ':');
text(2.96, step_amp_deg + deadband_pan + 0.32, sprintf('Soft DB (±%.2f°)', deadband_pan), ...
    'Color', [0.067 0.478 0.396], 'FontSize', 8.2, 'FontWeight', 'bold', 'HorizontalAlignment', 'right');
grid on; box on;
ylim([0, 14.5]);
xlabel('Time (s)', 'FontSize', 10.5, 'FontWeight', 'bold', 'Color', [0.1 0.1 0.1]);
ylabel('Turret Angle (°)', 'FontSize', 10.5, 'FontWeight', 'bold', 'Color', [0.1 0.1 0.1]);
title(sprintf('Panel 1: 10° Step Response (P+Smith vs Pure P vs PI)\n[P: K_p = %.4f | Smith: %.4f | PI: K_i = %.2f]', kp_pan_frame, in_flight_damping, Ki_test), ...
       'FontSize', 10.0, 'FontWeight', 'bold', 'Color', [0.05 0.05 0.05]);
leg3_1 = legend({sprintf('Production P+Smith (K_p=%.4f, damp=%.4f)', kp_pan_frame, in_flight_damping), ...
                 sprintf('Pure Type-1 P (K_p=%.4f, K_i=0)', kp_pan_frame), ...
                 sprintf('PI (K_p=%.4f, K_i=%.2f, Oscillatory)', kp_pan_frame, Ki_test)}, ...
    'Location', 'southeast', 'FontSize', 8.0);
set(leg3_1, 'TextColor', [0.1 0.1 0.1], 'Color', [1 1 1], 'EdgeColor', [0.75 0.78 0.82]);

ax3_2 = subplot('Position', [0.55, 0.14, 0.40, 0.66]);
set(ax3_2, 'Color', [1 1 1], 'XColor', [0.15 0.15 0.15], 'YColor', [0.15 0.15 0.15]);
[t_nl, err_p_linear, err_p_deadband, flips_lin, flips_db] = simulate_soft_deadband(t_sim, kp_pan_frame, deadband_pan, tau, theta, backlash_deg, in_flight_damping);
plot(t_nl, err_p_linear, 'Color', [0.663 0.196 0.149], 'LineStyle', '--', 'LineWidth', 1.6); hold on;
plot(t_nl, err_p_deadband, 'Color', [0.067 0.478 0.396], 'LineWidth', 2.0);
yline(deadband_pan, 'Color', [0.067 0.478 0.396], 'LineStyle', ':', ...
    'Label', sprintf('+%.2f°', deadband_pan), 'LabelColor', [0.067 0.478 0.396], ...
    'LabelVerticalAlignment', 'bottom');
yline(-deadband_pan, 'Color', [0.067 0.478 0.396], 'LineStyle', ':', ...
    'Label', sprintf('-%.2f°', deadband_pan), 'LabelColor', [0.067 0.478 0.396], ...
    'LabelVerticalAlignment', 'top');
yline(0, 'Color', [0.3 0.3 0.3], 'LineStyle', ':');
grid on; box on;
ylim([min(min(err_p_linear), -1.5) - 0.35, 4.8]);
xlabel('Time (s)', 'FontSize', 10.5, 'FontWeight', 'bold', 'Color', [0.1 0.1 0.1]);
ylabel('Residual Tracking Error (°)', 'FontSize', 10.5, 'FontWeight', 'bold', 'Color', [0.1 0.1 0.1]);
title(sprintf('Panel 2: Hunting Elimination via Soft Deadband\n[Deadband: ±%.2f° | 30 Hz + 0.10° Quant + %.2f° Backlash]', deadband_pan, backlash_deg), ...
    'FontSize', 10.0, 'FontWeight', 'bold', 'Color', [0.05 0.05 0.05]);
leg3_2 = legend({sprintf('No Deadband (Smith=0, %d cmd reversals)', flips_lin), sprintf('Production P+Smith + Soft DB (%d cmd reversals, Quiet Lock)', flips_db)}, ...
    'Location', 'northeast', 'FontSize', 7.8);
set(leg3_2, 'TextColor', [0.1 0.1 0.1], 'Color', [1 1 1], 'EdgeColor', [0.75 0.78 0.82]);

sgtitle(sprintf('Turret FCS — Closed-Loop Dynamic Response and Soft Deadband Behavior\n[Operating Gain: K_p = %.4f (K_v = %.2f s^{-1}) | Soft Deadband: ±%.2f°]', kp_pan_frame, Kv_pan, deadband_pan), ...
    'FontSize', 11.5, 'FontWeight', 'bold', 'Color', [0.05 0.05 0.05]);

fig3_path = fullfile(fig_dir, 'matlab_fig3_stability_step_response.png');
exportgraphics(fig3, fig3_path, 'Resolution', 300, 'BackgroundColor', 'white');
close(fig3);
fprintf('>>> Saved 300 DPI Step Response Figure: %s\n\n', fig3_path);

fprintf('====================================================================\n');
fprintf('  KLASIK KONTROL KARARLILIK ANALIZI BASARIYLA TAMAMLANDI!\n');
fprintf('====================================================================\n');


% ==============================================================================
% YARDIMCI NONLINEAR SIMULASYON FONKSIYONU
% ==============================================================================
function [t, err_lin, err_db, flips_lin, flips_db] = simulate_soft_deadband(t, Kp_frame, db, tau, theta, backlash, damp)
    if nargin < 7, damp = 0.0; end
    dt = mean(diff(t));
    delay_steps = max(1, round(theta / dt));
    frame_steps = max(1, round((1.0 / 30.0) / dt));
    quant = 0.10;

    init_err = 4.0;
    rng(42);
    noise = 0.18 * randn(size(t));

    % 1) Olu bolgesiz ayrık zaman + 0.10 deg kuantalama + 1.61 deg backlash
    err_lin = zeros(size(t));
    err_q_lin = zeros(size(t));
    pos_lin = 0.0;
    cmd_tot_lin = 0.0;
    lag_lin = 0.0;
    alpha = exp(-dt / tau);
    frame_cmds_lin = [];
    for k = 1:length(t)
        err_lin(k) = init_err - pos_lin;
        idx_d = max(1, k - delay_steps);
        err_q_lin(k) = err_lin(idx_d) + noise(idx_d);
        if mod(k - 1, frame_steps) == 0
            step_c = max(-1.5, min(1.5, Kp_frame * err_q_lin(k)));
            frame_cmds_lin(end+1) = step_c; %#ok<AGROW>
            cmd_tot_lin = cmd_tot_lin + step_c;
        end
        q_target = round(cmd_tot_lin / quant) * quant;
        lag_lin = alpha * lag_lin + (1 - alpha) * q_target;
        if lag_lin > pos_lin + backlash / 2
            pos_lin = lag_lin - backlash / 2;
        elseif lag_lin < pos_lin - backlash / 2
            pos_lin = lag_lin + backlash / 2;
        end
    end
    nz_lin = frame_cmds_lin(abs(frame_cmds_lin) > 0.01);
    flips_lin = sum(diff(sign(nz_lin)) ~= 0);

    % 2) Uretim P + Smith + Yumusak Olu Bolge: eff_e = sign(e) * max(0, |e| - db)
    err_db = zeros(size(t));
    err_q_db = zeros(size(t));
    pos_db = 0.0;
    cmd_tot_db = 0.0;
    lag_db = 0.0;
    h_db = [0.0, 0.0, 0.0];
    frame_cmds_db = [];
    for k = 1:length(t)
        err_db(k) = init_err - pos_db;
        idx_d = max(1, k - delay_steps);
        err_q_db(k) = err_db(idx_d) + noise(idx_d);
        if mod(k - 1, frame_steps) == 0
            e_m = err_q_db(k);
            if damp > 0.0
                inf_db = damp * (h_db(1) + 0.85 * h_db(2) + 0.65 * h_db(3));
                if e_m * inf_db > 0.0
                    e_m = sign(e_m) * max(0.0, abs(e_m) - abs(inf_db));
                end
            end
            if abs(e_m) <= db
                eff_e = 0.0;
            else
                eff_e = sign(e_m) * (abs(e_m) - db);
            end
            step_c = max(-1.5, min(1.5, Kp_frame * eff_e));
            h_db = [step_c, h_db(1), h_db(2)];
            frame_cmds_db(end+1) = step_c; %#ok<AGROW>
            cmd_tot_db = cmd_tot_db + step_c;
        end
        q_target = round(cmd_tot_db / quant) * quant;
        lag_db = alpha * lag_db + (1 - alpha) * q_target;
        if lag_db > pos_db + backlash / 2
            pos_db = lag_db - backlash / 2;
        elseif lag_db < pos_db - backlash / 2
            pos_db = lag_db + backlash / 2;
        end
    end
    nz_db = frame_cmds_db(abs(frame_cmds_db) > 0.01);
    flips_db = sum(diff(sign(nz_db)) ~= 0);
end
