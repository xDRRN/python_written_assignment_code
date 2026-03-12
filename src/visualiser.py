from bokeh.plotting import figure, output_file, save
from bokeh.models import ColumnDataSource, HoverTool, Legend
from bokeh.palettes import Category10
import pandas as pd
import numpy as np

class Visualiser:
    """
    Visualises the training curves, selected ideal functions,
    and mapped test points using an interactive Bokeh plot.
    """

    def __init__(self, train_df: pd.DataFrame, ideal_df: pd.DataFrame,
                 results_df: pd.DataFrame, best_matches: dict):
        """
        Initializes the visualisation tool.
        
        :param train_df: Training data containing x and y1..y4.
        :type train_df: pd.DataFrame
        :param ideal_df: Ideal function dataset.
        :type ideal_df: pd.DataFrame
        :param results_df: Output of the TestMapper containing test mappings.
        :type results_df: pd.DataFrame
        :param best_matches: Mapping from training columns to their assigned ideal columns.
        :type best_matches: dict
        """

        self.train_df = train_df.copy()
        self.ideal_df = ideal_df.copy()
        self.results_df = results_df.copy()
        self.best_matches = best_matches

    def create_plot(self, outpath="plot.html"):
        """
        Creates and saves the interactive visualisation.

        The plot includes:
        - Solid lines for training functions
        - Dashed lines for matched ideal functions
        - Colored scatter points for test data assignments
        
        :param outpath: Output HTML file name for the visualisation (default: "plot.html").
        """

        output_file(outpath, title="Training vs Ideal functions")

        p = figure(title="Training curves (solid) and matched ideal curves (dashed). Test points colored by assignment",
                   x_axis_label="x", y_axis_label="y", width=1000, height=600)
        palette = Category10[10]

        # plot training curves
        train_cols = [c for c in self.train_df.columns if c != "x"]
        for i, col in enumerate(train_cols):
            p.line(self.train_df["x"], self.train_df[col], line_width=2,
                   legend_label=f"train {col}", color=palette[i % len(palette)])

        # plot selected ideal curves (dashed)
        used_ideals = list(set(self.best_matches.values()))
        for j, icol in enumerate(used_ideals):
            p.line(self.ideal_df["x"], self.ideal_df[icol], line_width=2,
                   line_dash="dashed", legend_label=f"ideal {icol}", color=palette[(j+3) % len(palette)])

        # plot test points colored by assigned ideal
        df = self.results_df.copy()
        df["assigned"] = df["ideal_col"].fillna("unassigned")
        unique = df["assigned"].unique().tolist()
        color_map = {k: palette[i % len(palette)] for i,k in enumerate(unique)}

        for assigned_val in unique:
            sub = df[df["assigned"] == assigned_val]
            if sub.empty:
                continue
            col = color_map[assigned_val]
            label = assigned_val if assigned_val != "unassigned" else "unassigned"
            p.circle(sub["x"], sub["y_test"], size=6, color=col, alpha=0.8, legend_label=f"test {label}")

        hover = HoverTool(tooltips=[("x", "@x"), ("y_test", "@y_test"), ("ideal", "@ideal_col"), ("delta", "@delta")])
        p.add_tools(hover)
        p.legend.click_policy = "hide"

        save(p)