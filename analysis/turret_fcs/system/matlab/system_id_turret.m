function identified_model = system_id_turret(csv_file)
% SYSTEM_ID_TURRET Actuator + transport delay + backlash system identification
% for the 2-Axis Turret Platform from STM32 / C270 telemetry CSV logs.
%
% Usage:
%   identified_model = system_id_turret()              % Auto-discover newest log
%   identified_model = system_id_turret(csv_file_path) % Identify from explicit CSV
%
% Outputs:
%   - analysis/turret_fcs/figures/matlab/matlab_fig11_system_id_result.png
%   - analysis/turret_fcs/system/matlab/identified_model.mat

    ssot = load_ssot_params();
    script_dir = ssot.script_dir;
    project_root = ssot.project_root;
    logs_dir = ssot.logs_dir;
    fig_dir = ssot.fig_dir;

    fprintf('====================================================================\n');
    fprintf('  TURRET FCS // SISTEM TANIMLAMA VE TRANSFER FONKSIYONU KESTIRIMI   \n');
    fprintf('====================================================================\n\n');

    % --------------------------------------------------------------------------
    % 1. TELEMETRY AUTO-DISCOVERY & CSV LOADER
    % --------------------------------------------------------------------------
    if nargin < 1 || isempty(csv_file)
        csv_file = discover_latest_telemetry(logs_dir);
    elseif ~exist(csv_file, 'file')
        candidate = fullfile(project_root, csv_file);
        if exist(candidate, 'file')
            csv_file = candidate;
        else
            error('[ERROR] Telemetry CSV file not found: %s', csv_file);
        end
    end

    [~, csv_name, csv_ext] = fileparts(csv_file);
    fprintf('>>> Yuklenen Telemetri Dosyasi: %s%s\n', csv_name, csv_ext);

    opts = detectImportOptions(csv_file);
    opts.VariableNamingRule = 'preserve';
    tlm_table = readtable(csv_file, opts);

    var_names = tlm_table.Properties.VariableNames;
    is_optical_calib = all(ismember( ...
        {'t_mono_s', 'phase', 'axis', 'cmd_d_pan_deg', 'cmd_d_tilt_deg', 'cx_px', 'cy_px'}, ...
        var_names));

    tilt_model = struct('available', false);
    if is_optical_calib
        fprintf('>>> Format: Optik Kalibrasyon CSV (Alt-piksel C270 Kamera Yer Gercegi)\n');
        frame_w = double(ssot.fcs.optics.default_width);
        frame_h = double(ssot.fcs.optics.default_height);
        if ismember('frame_w', var_names) && ~isempty(tlm_table.frame_w)
            frame_w = double(tlm_table.frame_w(1));
        end
        if ismember('frame_h', var_names) && ~isempty(tlm_table.frame_h)
            frame_h = double(tlm_table.frame_h(1));
        end
        fx_px = (frame_w / 2.0) / tand(double(ssot.fcs.optics.h_fov_deg) / 2.0);
        fy_px = (frame_h / 2.0) / tand(double(ssot.fcs.optics.v_fov_deg) / 2.0);

        [t, cmd, servo] = extract_optical_axis(tlm_table, "pan", fx_px);
        [t_tilt, cmd_tilt, servo_tilt] = extract_optical_axis(tlm_table, "tilt", fy_px);
        has_servo_fb = true;
        dt_mean = median(diff(t));
        fs = 1.0 / dt_mean;
    else
        t_raw = tlm_table.time_sec;
        cmd_pan_raw = tlm_table.cmd_pan;

        if ismember('servo_pan_fb', var_names) && any(tlm_table.servo_pan_fb ~= 0)
            servo_pan_raw = tlm_table.servo_pan_fb;
            has_servo_fb = false;
            fprintf(['>>> UYARI: servo_pan_fb STM32 yazilimsal komut entegratorudur ' ...
                     '(Servo_GetPan -> current_pan); fiziksel potansiyometre/optik yer gercegi DEGILDIR.\n' ...
                     '>>> Mekanik servo tau/theta tanilamasi icin hw_calib_*.csv kullanin!\n']);
        else
            servo_pan_raw = cumsum(cmd_pan_raw);
            has_servo_fb = false;
            fprintf('>>> Optik yer gercegi bulunamadi, entegre komut referans aliniyor.\n');
        end

        if ismember('target_detected', var_names)
            valid_mask = (tlm_table.target_detected == 1) & (abs(cmd_pan_raw) > 0.01);
        else
            valid_mask = abs(cmd_pan_raw) > 0.01;
        end
        if sum(valid_mask) < 100
            valid_mask = true(size(t_raw));
        end

        idx_start = find(valid_mask, 1, 'first');
        idx_end = min(idx_start + 1200, length(t_raw));
        eval_idx = idx_start:idx_end;

        t = t_raw(eval_idx) - t_raw(eval_idx(1));
        cmd = cmd_pan_raw(eval_idx);
        servo = servo_pan_raw(eval_idx) - servo_pan_raw(eval_idx(1));
        dt_mean = median(diff(t));
        fs = 1.0 / dt_mean;
    end

    fprintf('>>> Analiz Penceresi: %.2f saniye (%d ornek, Ortalama Ornekleme: %.1f Hz)\n\n', ...
        t(end), length(t), fs);

    % --------------------------------------------------------------------------
    % 2. TRANSPORT DELAY & MECHANICAL BACKLASH DIAGNOSTICS
    % --------------------------------------------------------------------------
    fprintf('--- 1) GECIKME VE MEKANIK DISLI BOSLUGU ANALIZI ---\n');

    reversal_lags = [];
    backlash_vals = [];
    for i = 2:(length(cmd) - 20)
        if (cmd(i - 1) * cmd(i) < 0) && (abs(cmd(i)) > 0.15 || abs(cmd(i - 1)) > 0.15)
            c_dir = sign(cmd(i));
            sp_start = servo(i);
            cum_step = 0;
            for k = i:min(i + 25, length(servo))
                cum_step = cum_step + abs(cmd(k));
                delta_sp = (servo(k) - sp_start) * c_dir;
                if delta_sp > 0.04
                    reversal_lags(end + 1) = k - i; %#ok<AGROW>
                    backlash_vals(end + 1) = cum_step; %#ok<AGROW>
                    break;
                end
            end
        end
    end

    if ~isempty(reversal_lags)
        delay_frames = median(reversal_lags);
        delay_sec = delay_frames * dt_mean;
        backlash_deg = median(backlash_vals);
    else
        delay_sec = ssot.plant.theta_s;
        delay_frames = round(delay_sec / dt_mean);
        backlash_deg = ssot.fcs.actuator.backlash_deg;
    end

    fprintf('  * Olculen Tasiyici Gecikme (Transport Delay): %.1f ms (%.1f kare)\n', delay_sec * 1000, delay_frames);
    fprintf('  * Olculen Mekanik Disli Boslugu (Backlash):   %.2f derece\n\n', backlash_deg);

    % --------------------------------------------------------------------------
    % 3. TYPE-1 FOPDT SERVO MODEL FIT (fminsearch)
    % --------------------------------------------------------------------------
    fprintf('--- 2) TRANSFER FONKSIYONU PARAMETRE OPTIMIZASYONU ---\n');

    cost_fun = @(p) compute_fopdt_cost(p, t, cmd, servo, dt_mean);
    p0 = [ssot.plant.k_nom, ssot.plant.tau_s, delay_sec];
    lb = [0.5, 0.005, 0.010];
    ub = [1.5, 0.150, 0.180];

    options = optimset('Display', 'off', 'MaxIter', 400, 'TolX', 1e-5, 'TolFun', 1e-5);
    p_opt = fminsearch(cost_fun, p0, options);
    p_opt = max(lb, min(ub, p_opt));

    K_fopdt = p_opt(1);
    tau_fopdt = p_opt(2);
    theta_fopdt = p_opt(3);

    servo_model = simulate_tip1_servo(p_opt, t, cmd, dt_mean);
    err_fit = servo - servo_model;
    rmse_deg = sqrt(mean(err_fit.^2));
    ss_tot = sum((servo - mean(servo)).^2);
    ss_res = sum(err_fit.^2);
    r_squared = 1 - (ss_res / max(ss_tot, 1e-6));
    fit_percent = (1 - norm(err_fit) / max(norm(servo - mean(servo)), 1e-6)) * 100;

    fprintf('  * Kazanc (K):                     %.4f (SSOT: %.3f)\n', K_fopdt, ssot.plant.k_nom);
    fprintf('  * Zaman Sabiti (tau):             %.4f s (%.1f ms, SSOT: %.1f ms)\n', ...
        tau_fopdt, tau_fopdt * 1000, ssot.plant.tau_s * 1000);
    fprintf('  * Efektif Olu Zaman (theta):      %.4f s (%.1f ms, SSOT: %.1f ms)\n', ...
        theta_fopdt, theta_fopdt * 1000, ssot.plant.theta_s * 1000);
    fprintf('  * Model RMSE:                     %.4f derece\n', rmse_deg);
    fprintf('  * R-Kare (R^2):                   %.4f (%% %.2f Fit)\n\n', r_squared, fit_percent);

    if is_optical_calib && length(t_tilt) >= 40
        dt_tilt = median(diff(t_tilt));
        p_tilt = fminsearch(@(p) compute_fopdt_cost(p, t_tilt, cmd_tilt, servo_tilt, dt_tilt), p0, options);
        p_tilt = max(lb, min(ub, p_tilt));
        servo_tilt_model = simulate_tip1_servo(p_tilt, t_tilt, cmd_tilt, dt_tilt);
        err_tilt = servo_tilt - servo_tilt_model;
        rmse_tilt = sqrt(mean(err_tilt.^2));
        ss_tot_t = sum((servo_tilt - mean(servo_tilt)).^2);
        r2_tilt = 1 - (sum(err_tilt.^2) / max(ss_tot_t, 1e-6));
        fit_pct_tilt = (1 - norm(err_tilt) / max(norm(servo_tilt - mean(servo_tilt)), 1e-6)) * 100;

        tilt_model.available = true;
        tilt_model.K = p_tilt(1);
        tilt_model.tau = p_tilt(2);
        tilt_model.theta = p_tilt(3);
        tilt_model.rmse_deg = rmse_tilt;
        tilt_model.r_squared = r2_tilt;
        tilt_model.fit_percent = fit_pct_tilt;
        fprintf('--- 2B) TILT EKSENI FOPDT OPTIK FIT ---\n');
        fprintf('  * K=%.4f | tau=%.1f ms | theta=%.1f ms | RMSE=%.4f deg | Fit=%.2f%%\n\n', ...
            tilt_model.K, tilt_model.tau * 1000, tilt_model.theta * 1000, rmse_tilt, fit_pct_tilt);
    end

    if isfield(ssot, 'sysid') && isfield(ssot.sysid, 'loaded') && ssot.sysid.loaded
        fprintf('--- PYTHON SYSID CAPRAZ DOGRULAMA ---\n');
        fprintf('  * Python SysID Pan : tau=%.1f ms, theta=%.1f ms, backlash=%.2f deg\n', ...
            ssot.sysid.tau_pan_s * 1000, ssot.sysid.delay_mean_s * 1000, ssot.sysid.backlash_pan_deg);
        fprintf('  * MATLAB FOPDT Pan : tau=%.1f ms, theta=%.1f ms, backlash=%.2f deg\n\n', ...
            tau_fopdt * 1000, theta_fopdt * 1000, backlash_deg);
    end

    % --------------------------------------------------------------------------
    % 4. SYSTEM IDENTIFICATION TOOLBOX CROSS-CHECK (tfest, compare, resid)
    % --------------------------------------------------------------------------
    sysid_tb = struct('available', false, 'status', 'Toolbox unavailable', ...
        'val_fit_tf1_pct', NaN, 'val_fit_tf2_pct', NaN, ...
        'resid_whiteness_pct', NaN, 'resid_xcorr_pass_pct', NaN);

    if license('test', 'Identification_Toolbox') && exist('iddata', 'file') && exist('tfest', 'file')
        try
            vel_meas = [0; diff(servo)] / dt_mean;
            u_rate = cmd / dt_mean;
            n_tot = length(vel_meas);
            n_tr = max(60, floor(0.70 * n_tot));

            z_tr = iddata(vel_meas(1:n_tr), u_rate(1:n_tr), dt_mean);
            z_val = iddata(vel_meas((n_tr + 1):end), u_rate((n_tr + 1):end), dt_mean);

            sys_tf1 = tfest(z_tr, 1, 0, NaN);
            sys_tf2 = tfest(z_tr, 2, 0, NaN);

            [~, fit_tf1, ~] = compare(z_val, sys_tf1);
            [~, fit_tf2, ~] = compare(z_val, sys_tf2);
            pvec1 = getpvec(sys_tf1);
            pcov1 = getcov(sys_tf1);
            psig1 = sqrt(max(0.0, diag(pcov1)));

            e_res = resid(z_val, sys_tf1);
            r_vec = double(e_res.OutputData(:));
            u_val = double(z_val.InputData(:));
            [whiteness_pct, xcorr_pct] = compute_residual_stats(r_vec, u_val, 20);

            sysid_tb.available = true;
            sysid_tb.status = 'Converged';
            sysid_tb.sys_tf1 = sys_tf1;
            sysid_tb.sys_tf2 = sys_tf2;
            sysid_tb.param_vec = pvec1;
            sysid_tb.param_sigma = psig1;
            sysid_tb.val_fit_tf1_pct = fit_tf1;
            sysid_tb.val_fit_tf2_pct = fit_tf2;
            sysid_tb.resid_whiteness_pct = whiteness_pct;
            sysid_tb.resid_xcorr_pass_pct = xcorr_pct;

            fprintf('--- 3) SYSTEM IDENTIFICATION TOOLBOX (70/30 OUT-OF-SAMPLE) ---\n');
            fprintf('  * tfest(1,0) Val Fit: %.2f%% | tfest(2,0) Val Fit: %.2f%%\n', fit_tf1, fit_tf2);
            fprintf('  * 1-sigma Param Std:  [%s]\n', num2str(psig1(:)', ' %.4g'));
            fprintf('  * Residual 99%% CI:    Whiteness = %.1f%%, Input XCorr = %.1f%%\n\n', ...
                whiteness_pct, xcorr_pct);
        catch ME
            sysid_tb.status = sprintf('Skipped (%s)', ME.message);
            fprintf('  * System ID Toolbox cross-check skipped: %s\n\n', ME.message);
        end
    else
        fprintf('  * System ID Toolbox unavailable (using Type-1 fminsearch solver).\n\n');
    end

    % --------------------------------------------------------------------------
    % 5. CONTINUOUS TRANSFER FUNCTIONS (CONTROL SYSTEM TOOLBOX)
    % --------------------------------------------------------------------------
    s = tf('s');
    G_vel = (K_fopdt / (tau_fopdt * s + 1)) * exp(-theta_fopdt * s);
    G_pos = (K_fopdt / (s * (tau_fopdt * s + 1))) * exp(-theta_fopdt * s);
    wn = 1.0 / tau_fopdt;
    zeta = 0.76;
    G_sopdt = (K_fopdt * wn^2 / (s^2 + 2*zeta*wn*s + wn^2)) * exp(-theta_fopdt * s);

    fprintf('--- 4) BELIRLENEN TRANSFER FONKSIYONLARI ---\n');
    fprintf('1) Aci Hizi (FOPDT):\n');
    disp(G_vel);
    fprintf('2) Taret Aci Konumu (Tip-1 Servomekanizma):\n');
    disp(G_pos);
    fprintf('3) 2. Derece Eyleyici Modeli (SOPDT):\n');
    disp(G_sopdt);

    % --------------------------------------------------------------------------
    % 6. THESIS-GRADE 4-PANEL SYSTEM IDENTIFICATION FIGURE
    % --------------------------------------------------------------------------
    fig = create_thesis_figure([100, 100, 1140, 820], 'Turret FCS - System Identification Analysis');

    c_meas  = [0.106, 0.310, 0.447];
    c_model = [0.663, 0.196, 0.149];
    c_cmd   = [0.067, 0.478, 0.396];
    c_err   = [0.424, 0.204, 0.514];

    % Panel 1: Command, Measured Servo & Model Response
    subplot(2, 2, 1);
    plot(t, cmd, 'Color', c_cmd, 'LineWidth', 1.2, 'LineStyle', '--'); hold on;
    plot(t, servo, 'Color', c_meas, 'LineWidth', 1.7);
    plot(t, servo_model, 'Color', c_model, 'LineWidth', 1.7);
    grid on; box on;
    xlabel('Time (s)', 'FontSize', 10.5, 'FontWeight', 'bold');
    ylabel('Angle (deg)', 'FontSize', 10.5, 'FontWeight', 'bold');
    title('Panel 1: Command, Measured Servo and Model Response', 'FontSize', 11, 'FontWeight', 'bold');
    legend({'Issued Command', 'Measured Servo', sprintf('Type-1 Model (Fit: %.1f%%)', fit_percent)}, ...
        'Location', 'best', 'FontSize', 8.5);

    % Panel 2: Model Residuals
    subplot(2, 2, 2);
    plot(t, err_fit, 'Color', c_err, 'LineWidth', 1.2); hold on;
    yline(0, 'Color', [0.3 0.3 0.3], 'LineStyle', '--', 'LineWidth', 0.9, 'HandleVisibility', 'off');
    yline(rmse_deg, 'Color', c_model, 'LineStyle', ':', 'LineWidth', 1.5);
    yline(-rmse_deg, 'Color', c_model, 'LineStyle', ':', 'LineWidth', 1.5, 'HandleVisibility', 'off');
    grid on; box on;
    xlabel('Time (s)', 'FontSize', 10.5, 'FontWeight', 'bold');
    ylabel('Residual Error (deg)', 'FontSize', 10.5, 'FontWeight', 'bold');
    if sysid_tb.available && ~isnan(sysid_tb.val_fit_tf1_pct)
        title(sprintf('Panel 2: Residuals (RMSE = %.3f deg | Val Fit = %.1f%%)', rmse_deg, sysid_tb.val_fit_tf1_pct), ...
            'FontSize', 10.5, 'FontWeight', 'bold');
    else
        title(sprintf('Panel 2: Model Fit Residuals (RMSE = %.3f deg)', rmse_deg), 'FontSize', 11, 'FontWeight', 'bold');
    end
    res_span = max(0.05, max(abs(err_fit)) * 1.35);
    ylim([-res_span, res_span]);
    legend({'Fit Residual Error', sprintf('+/-1 RMSE Band (+/-%.3f deg)', rmse_deg)}, 'Location', 'northeast', 'FontSize', 8.5);

    % Panel 3: Reversal Hysteresis & Gear Backlash
    subplot(2, 2, 3);
    if length(reversal_lags) >= 5
        histogram(backlash_vals, 8, 'FaceColor', c_meas, 'EdgeColor', [0.1 0.1 0.1], 'FaceAlpha', 0.82);
        xlabel('Absorbed Command Angle (deg)', 'FontSize', 10.5, 'FontWeight', 'bold');
        ylabel('Event Count', 'FontSize', 10.5, 'FontWeight', 'bold');
        title(sprintf('Panel 3: Gear Backlash Distribution (Median = %.2f deg)', backlash_deg), ...
            'FontSize', 11, 'FontWeight', 'bold');
    else
        d_servo = [0; diff(servo)];
        idx_plot = 1:min(500, length(cmd));
        scatter(cmd(idx_plot), d_servo(idx_plot), 20, c_meas, 'filled', 'MarkerFaceAlpha', 0.65); hold on;
        xline(0, 'k--', 'LineWidth', 0.9);
        yline(0, 'k--', 'LineWidth', 0.9);
        xline(backlash_deg / 2, 'Color', c_model, 'LineStyle', ':', 'LineWidth', 1.4);
        xline(-backlash_deg / 2, 'Color', c_model, 'LineStyle', ':', 'LineWidth', 1.4);
        xlabel('Commanded Step (deg/frame)', 'FontSize', 10.5, 'FontWeight', 'bold');
        ylabel('Measured Servo Motion (deg/frame)', 'FontSize', 10.5, 'FontWeight', 'bold');
        title(sprintf('Panel 3: Mechanical Hysteresis (Backlash = %.2f deg)', backlash_deg), ...
            'FontSize', 11, 'FontWeight', 'bold');
        xlim([-1.6, 1.6]); ylim([-1.6, 1.6]);
    end
    grid on; box on;

    % Panel 4: Unit Step Response Comparison (FOPDT vs SOPDT)
    subplot(2, 2, 4);
    t_step = linspace(0, 0.35, 500);
    G_fopdt_delay = tf(K_fopdt, [tau_fopdt, 1], 'InputDelay', theta_fopdt);
    G_sopdt_delay = tf(K_fopdt * wn^2, [1, 2*zeta*wn, wn^2], 'InputDelay', theta_fopdt);

    [y_fopdt, t_out] = step(G_fopdt_delay, t_step);
    [y_sopdt, ~] = step(G_sopdt_delay, t_step);
    y_fopdt = squeeze(y_fopdt);
    y_sopdt = squeeze(y_sopdt);

    plot(t_out, y_fopdt, 'Color', c_model, 'LineWidth', 2.0); hold on;
    plot(t_out, y_sopdt, 'Color', c_meas, 'LineWidth', 1.7, 'LineStyle', '--');
    xline(theta_fopdt, 'Color', [0.25 0.25 0.25], 'LineStyle', '--', ...
        'Label', sprintf('Dead Time (%.1f ms)', theta_fopdt * 1000), 'LabelColor', [0.1 0.1 0.1], ...
        'LabelOrientation', 'horizontal', 'LabelVerticalAlignment', 'top', 'LabelHorizontalAlignment', 'right');
    yline(K_fopdt, 'Color', [0.35 0.35 0.35], 'LineStyle', ':');
    grid on; box on;
    xlabel('Time (s)', 'FontSize', 10.5, 'FontWeight', 'bold');
    ylabel('Amplitude', 'FontSize', 10.5, 'FontWeight', 'bold');
    title('Panel 4: FOPDT and SOPDT Unit Step Responses', 'FontSize', 11, 'FontWeight', 'bold');
    ylim([-0.05, max(K_fopdt, 1.0) * 1.25]);
    xlim([0, 0.35]);
    legend({'1st-Order Plus Dead Time (FOPDT)', '2nd-Order Plus Dead Time (SOPDT)'}, 'Location', 'southeast', 'FontSize', 8.5);

    sgtitle(sprintf('Turret FCS — Hardware Telemetry Fit (%s)\n[K = %.3f, tau = %.1f ms, theta = %.1f ms, Backlash = %.2f deg]', ...
        [csv_name csv_ext], K_fopdt, tau_fopdt * 1000, theta_fopdt * 1000, backlash_deg), ...
        'FontSize', 11.5, 'FontWeight', 'bold', 'Interpreter', 'none');

    fig_path = fullfile(fig_dir, 'matlab_fig11_system_id_result.png');
    save_thesis_figure(fig, fig_path);
    fprintf('>>> 300 DPI Akademik Grafik Kaydedildi: %s\n', fig_path);

    % --------------------------------------------------------------------------
    % 7. EXPORT IDENTIFIED_MODEL.MAT
    % --------------------------------------------------------------------------
    identified_model = struct();
    identified_model.csv_file = csv_file;
    identified_model.is_optical_calib = is_optical_calib;
    identified_model.has_servo_fb = has_servo_fb;
    identified_model.K = K_fopdt;
    identified_model.tau = tau_fopdt;
    identified_model.theta = theta_fopdt;
    identified_model.delay_ms = theta_fopdt * 1000;
    identified_model.backlash_deg = backlash_deg;
    identified_model.rmse_deg = rmse_deg;
    identified_model.r_squared = r_squared;
    identified_model.fit_percent = fit_percent;
    identified_model.tilt = tilt_model;
    identified_model.G_vel = G_vel;
    identified_model.G_pos = G_pos;
    identified_model.G_sopdt = G_sopdt;
    identified_model.sysid_toolbox = sysid_tb;
    identified_model.timestamp = char(datetime('now', 'Format', 'yyyy-MM-dd HH:mm:ss'));

    mat_path = fullfile(script_dir, 'identified_model.mat');
    save(mat_path, 'identified_model');
    fprintf('>>> Tanimlanan Model Parametreleri Kaydedildi: %s\n\n', mat_path);
    fprintf('====================================================================\n');
    fprintf('  SISTEM TANIMLAMA BASARIYLA TAMAMLANDI!\n');
    fprintf('====================================================================\n');
end

% ==============================================================================
% YARDIMCI FONKSIYONLAR
% ==============================================================================
function csv_file = discover_latest_telemetry(logs_dir)
    calib_files = dir(fullfile(logs_dir, 'calibration', 'hw_calib_*.csv'));
    if ~isempty(calib_files)
        calib_files = calib_files([calib_files.bytes] > 1024);
        if ~isempty(calib_files)
            [~, newest_c] = max([calib_files.datenum]);
            csv_file = fullfile(calib_files(newest_c).folder, calib_files(newest_c).name);
            return;
        end
    end

    csv_files = dir(fullfile(logs_dir, '**', 'telemetry_test_*.csv'));
    if isempty(csv_files)
        csv_files = dir(fullfile(logs_dir, '**', '*.csv'));
    end
    if isempty(csv_files)
        error('[ERROR] No telemetry CSV file found under: %s', logs_dir);
    end
    csv_files = csv_files(~endsWith({csv_files.name}, '_events.csv') & [csv_files.bytes] > 1024);
    if isempty(csv_files)
        error('[ERROR] No non-empty telemetry CSV file found under: %s', logs_dir);
    end
    [~, newest_idx] = max([csv_files.datenum]);
    csv_file = fullfile(csv_files(newest_idx).folder, csv_files(newest_idx).name);
end

function [t_ax, cmd_ax, servo_ax] = extract_optical_axis(tlm_table, axis_name, focal_px)
    phase_str = string(tlm_table.phase);
    axis_str = string(tlm_table.axis);
    if strcmpi(axis_name, 'pan')
        px_all = double(tlm_table.cx_px);
        cmd_all = double(tlm_table.cmd_d_pan_deg);
    else
        px_all = double(tlm_table.cy_px);
        cmd_all = double(tlm_table.cmd_d_tilt_deg);
    end
    t_all = double(tlm_table.t_mono_s);

    excite_mask = (phase_str == "SYSID_EXCITE") & (axis_str == axis_name);
    if sum(excite_mask) < 40
        excite_mask = startsWith(phase_str, "STEP_") & (axis_str == axis_name);
    end
    if sum(excite_mask) < 40
        excite_mask = (axis_str == axis_name);
    end

    pre_mask = (phase_str == "SYSID_PRE_HOLD") & (axis_str == axis_name);
    if any(pre_mask)
        px0 = median(px_all(pre_mask));
    else
        static_mask = (phase_str == "STATIC_BASELINE");
        if any(static_mask)
            px0 = median(px_all(static_mask));
        else
            idx_first = find(excite_mask, 1, 'first');
            px0 = px_all(idx_first);
        end
    end

    t_sub = t_all(excite_mask);
    [t_sub, order] = sort(t_sub);
    cmd_sub = cmd_all(excite_mask);
    cmd_sub = cmd_sub(order);
    px_sub = px_all(excite_mask);
    px_sub = px_sub(order);

    t_ax = t_sub - t_sub(1);
    cmd_ax = cmd_sub;
    opt_ang = atan((px_sub - px0) / max(1.0, focal_px)) * (180.0 / pi);
    cum_cmd = cumsum(cmd_ax);
    if dot(cum_cmd - mean(cum_cmd), opt_ang - mean(opt_ang)) < 0
        opt_ang = -opt_ang;
    end
    servo_ax = opt_ang - opt_ang(1);
end

function [whiteness_pct, xcorr_pct] = compute_residual_stats(e_vec, u_vec, max_lag)
    e0 = e_vec(:) - mean(e_vec);
    u0 = u_vec(:) - mean(u_vec);
    n = length(e0);
    ci_99 = 2.576 / sqrt(max(n, 1));
    e_norm = sum(e0.^2);
    u_norm = sqrt(sum(e0.^2) * sum(u0.^2));

    ac_pass = 0;
    xc_pass = 0;
    lags = 1:min(max_lag, max(1, floor(n / 4)));
    for L = lags
        ac = sum(e0(1:(n - L)) .* e0((1 + L):n)) / max(e_norm, 1e-12);
        xc = sum(e0((1 + L):n) .* u0(1:(n - L))) / max(u_norm, 1e-12);
        if abs(ac) <= ci_99, ac_pass = ac_pass + 1; end
        if abs(xc) <= ci_99, xc_pass = xc_pass + 1; end
    end
    whiteness_pct = 100.0 * ac_pass / max(length(lags), 1);
    xcorr_pct = 100.0 * xc_pass / max(length(lags), 1);
end

function cost = compute_fopdt_cost(p, t, cmd, y_true, dt)
    y_sim = simulate_tip1_servo(p, t, cmd, dt);
    cost = sqrt(mean((y_true - y_sim).^2));
end

function y_sim = simulate_tip1_servo(p, t, cmd, dt)
    K = p(1);
    tau = max(p(2), 1e-4);
    theta = p(3);

    delay_steps = max(0, round(theta / dt));
    cmd_delayed = zeros(size(cmd));
    if delay_steps < length(cmd)
        cmd_delayed((delay_steps + 1):end) = cmd(1:(end - delay_steps));
    end

    alpha = exp(-dt / tau);
    pos = zeros(size(cmd));
    v_curr = 0;
    p_curr = 0;
    for k = 2:length(t)
        v_curr = alpha * v_curr + (1 - alpha) * K * cmd_delayed(k);
        p_curr = p_curr + v_curr;
        pos(k) = p_curr;
    end
    y_sim = pos;
end
