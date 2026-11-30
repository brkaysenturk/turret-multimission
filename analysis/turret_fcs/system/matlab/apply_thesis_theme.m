function apply_thesis_theme()
% APPLY_THESIS_THEME Applies the unified publication-grade light academic
% theme (white background, high-contrast ink, Times New Roman) to groot.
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
end
