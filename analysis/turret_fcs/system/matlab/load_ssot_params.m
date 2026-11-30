function ssot = load_ssot_params()
% LOAD_SSOT_PARAMS Load Single-Source-of-Truth Turret Multi-Mission parameters
% from analysis/turret_fcs/system/matlab/ssot_params.json (exported from
% turret_fcs/config.py, turret_basket/config.py, and turret_dart/config.py),
% verify exact ZOH discrete actuator parity (< 1e-9) with Python, and apply
% the unified publication-grade thesis theme.

    script_dir = fileparts(mfilename('fullpath'));
    curr = script_dir;
    while ~isempty(curr) && ~exist(fullfile(curr, 'turret_fcs', 'config.py'), 'file')
        parent = fileparts(curr);
        if strcmp(parent, curr), break; end
        curr = parent;
    end
    project_root = curr;

    json_path = fullfile(script_dir, 'ssot_params.json');
    if ~exist(json_path, 'file')
        error(['SSOT JSON missing: %s. Run ' ...
               'python -B analysis/turret_fcs/system/matlab/export_ssot_params.py first.'], ...
               json_path);
    end

    raw = jsondecode(fileread(json_path));
    ssot = raw;
    ssot.script_dir = script_dir;
    ssot.project_root = project_root;
    ssot.fig_dir = fullfile(project_root, 'analysis', 'turret_fcs', 'figures', 'matlab');
    if ~exist(ssot.fig_dir, 'dir')
        mkdir(ssot.fig_dir);
    end
    ssot.logs_dir = fullfile(project_root, 'logs', 'turret_fcs');
    if ~exist(ssot.logs_dir, 'dir')
        ssot.logs_dir = fullfile(project_root, 'turret_fcs', 'logs');
    end

    % Reconstruct exact ZOH discrete Type-1 actuator matrices and check Python parity
    p = raw.plant;
    A_c = [0.0, 1.0; 0.0, -1.0 / p.tau_s];
    B_c = [0.0; p.k_nom / (p.tau_s * p.ts_s)];
    aug = zeros(3, 3);
    aug(1:2, 1:2) = A_c * p.ts_s;
    aug(1:2, 3) = B_c * p.ts_s;
    exp_aug = expm(aug);
    A_d = exp_aug(1:2, 1:2);
    B_d = exp_aug(1:2, 3);

    py_Ad = double(p.A_d);
    py_Bd = double(p.B_d);
    max_err = max([max(abs(A_d(:) - py_Ad(:))), max(abs(B_d(:) - py_Bd(:)))]);
    if max_err >= 1e-9
        error('Turret SSOT actuator ZOH parity mismatch with Python: max_err = %.3e', max_err);
    end

    ssot.A_c = A_c;
    ssot.B_c = B_c;
    ssot.A_d = A_d;
    ssot.B_d = B_d;
    ssot.parity_max_err = max_err;

    % Apply unified academic light theme
    apply_thesis_theme();
end
