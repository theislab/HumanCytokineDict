"""Small plotting helpers using the figure_1_to_4 typography and output conventions."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
import seaborn as sns
from greek_letters import greek_letters_for_display

def cm_to_inches(cm_tuple):
    return tuple(x / 2.54 for x in cm_tuple)

def setup_plotting_environment():
    """Match the main figure notebooks without importing their analysis code."""
    plt.rcdefaults()
    font_manager.fontManager.ttflist = [font_entry for font_entry in font_manager.fontManager.ttflist if 'helvetica-compressed' not in font_entry.fname.lower()]
    font_manager.fontManager._findfont_cached.cache_clear()
    plt.rcParams.update({'font.size': 6, 'font.family': 'Helvetica', 'font.style': 'normal', 'font.weight': 'normal',
        'font.stretch': 'normal', 'axes.titleweight': 'normal', 'axes.labelweight': 'normal', 'svg.fonttype': 'none',
        'pdf.fonttype': 42, 'ps.fonttype': 42})

def plot_matrix(matrix, path, label, shared=None, vmax=None, cmap='cividis_r'):
    """Draw a cytokine-by-cell heatmap; red outlines mark shared database support."""
    fig, ax = plt.subplots(figsize=cm_to_inches((8, max(6, 0.24 * len(matrix) + 2))))
    sns.heatmap(matrix, ax=ax, cmap=cmap, vmin=0, vmax=vmax, cbar_kws={'label': label, 'shrink': 0.5}, yticklabels=True)
    ax.set_xticklabels([greek_letters_for_display(label.get_text()) for label in ax.get_xticklabels()])
    ax.set_yticklabels([greek_letters_for_display(label.get_text()) for label in ax.get_yticklabels()])
    if shared is not None:
        shared = shared.reindex(index=matrix.index, columns=matrix.columns).astype('boolean').fillna(False)
        for i, j in np.argwhere(shared.to_numpy(dtype=bool)):
            ax.add_patch(Rectangle((j, i), 1, 1, linewidth=0.5, edgecolor='red', facecolor='none'))
    ax.set_xlabel('')
    ax.set_ylabel('')
    ax.tick_params(axis='both', length=0)
    fig.savefig(path, bbox_inches='tight', dpi=300)
    plt.show()
    plt.close(fig)

def plot_response_comparison(comparison, correlations, path):
    """Plot the human responses used in the high-quality database comparison."""
    selected = comparison[comparison['high_quality']]
    summary = correlations[(correlations['subset'] == 'high_quality') & (correlations['cell_type'] == 'all')].iloc[0]
    fig, ax = plt.subplots(figsize=cm_to_inches((7, 5)))
    ax.scatter(selected['response_magnitude'], np.log2(selected['scaled_papers'] + 1), s=7, color='tab:purple', edgecolors='none')
    ax.set_title(greek_letters_for_display(f"rho={summary['rho']:.2f}, n={int(summary['n'])}"))
    ax.set_xlabel('Cytokine response magnitude')
    ax.set_ylabel('log2(scaled supporting papers + 1)')
    ax.set_xlim(-5, 105)
    ax.set_ylim(-0.3, 7)
    fig.tight_layout()
    fig.savefig(path, bbox_inches='tight', dpi=300)
    plt.show()
    plt.close(fig)
