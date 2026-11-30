function save_thesis_figure(fig, out_path)
% SAVE_THESIS_FIGURE Exports figure at 300 DPI with explicit white background
% matching self-balancing-robot publication styling and closes the figure.
    set(fig, 'Color', [1 1 1], 'InvertHardcopy', 'off');
    exportgraphics(fig, out_path, 'Resolution', 300, 'BackgroundColor', 'white');
    close(fig);
end
