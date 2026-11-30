function run_all_matlab_analysis()
% RUN_ALL_MATLAB_ANALYSIS Executes all 7 offline MATLAB R2025b verification
% scripts, generates all 9 300 DPI figures under
% analysis/turret_fcs/figures/matlab/, builds Simulink (.slx) models, and
% verifies all figure outputs exist and are non-trivial.
% (Physical HIL `turret_hil_runner.m` and `system_id_turret.m` require live
% hardware or bench logs and are excluded from the offline batch.)

    ssot = load_ssot_params();
    script_dir = ssot.script_dir;
    fig_dir = ssot.fig_dir;
    fprintf('>>> Turret SSOT parity verified: max_err = %.3e\n', ssot.parity_max_err);

    modules = {
        'control_stability_analysis.m', ...
        'robust_nonlinear_stability_analysis.m', ...
        'build_turret_mil_stateflow.m', ...
        'run_turret_mil_verification.m', ...
        'mpc_vs_controllers_benchmark.m', ...
        'simscape_turret_dynamics.m', ...
        'kalman_ilc_ballistics_analysis.m'
    };

    for i = 1:length(modules)
        run_isolated_script(fullfile(script_dir, modules{i}));
    end

    expected_figs = {
        'matlab_fig1_stability_root_locus.png', ...
        'matlab_fig2_stability_bode_nyquist.png', ...
        'matlab_fig3_stability_step_response.png', ...
        'matlab_fig4_robust_zdomain_sensitivity.png', ...
        'matlab_fig5_describing_function_limit_cycle.png', ...
        'matlab_fig6_simulink_mil_stateflow.png', ...
        'matlab_fig7_mpc_benchmark.png', ...
        'matlab_fig8_simscape_torque_inertia.png', ...
        'matlab_fig9_kalman_dare_and_ilc_stability.png'
    };

    for i = 1:length(expected_figs)
        fpath = fullfile(fig_dir, expected_figs{i});
        if ~exist(fpath, 'file')
            error('Expected MATLAB figure was not created: %s', fpath);
        end
        d = dir(fpath);
        if d.bytes < 10000
            error('Generated figure is unexpectedly small (%d bytes): %s', d.bytes, fpath);
        end
    end

    fprintf('\n====================================================================\n');
    fprintf('  ALL 9 TURRET MATLAB R2025b FIGURES VERIFIED COMPLETE!             \n');
    fprintf('  Output directory: %s\n', fig_dir);
    fprintf('====================================================================\n');
end

function run_isolated_script(script_path)
% Isolates script execution in its own function workspace so `clear` inside
% individual analysis scripts does not clear run_all_matlab_analysis state.
    run(script_path);
end
