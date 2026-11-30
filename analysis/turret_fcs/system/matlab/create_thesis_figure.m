function fig = create_thesis_figure(pos, fig_name)
% CREATE_THESIS_FIGURE Creates a pure light-theme offscreen figure so
% MATLAB R2025b dark OS themes never render black canvases or dark axes.
    if nargin >= 2 && ~isempty(fig_name)
        fig = figure('Name', fig_name, 'Units', 'pixels', 'Position', pos, ...
            'Color', [1 1 1], 'InvertHardcopy', 'off', 'Visible', 'off');
    else
        fig = figure('Units', 'pixels', 'Position', pos, ...
            'Color', [1 1 1], 'InvertHardcopy', 'off', 'Visible', 'off');
    end
    if isprop(fig, 'Theme')
        try
            fig.Theme = 'light';
        catch
            % Fallback for older releases without Figure.Theme
        end
    end
end
