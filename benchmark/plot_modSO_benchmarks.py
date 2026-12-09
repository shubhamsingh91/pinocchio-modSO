#!/usr/bin/env python3
"""
Plot SO Modified Derivatives Benchmarks
Generates bar charts for ID and FD second-order derivative timings.
Up to 7 bars per model (a bar with no data in any model is left out):
  1. FO analytical (cyan)
  2. Full SO analytical (orange) — T-Ro tensor approach
  3. Mod SO analytical (green) — our new algorithm
  4. Hand-derived forward-over-reverse, 2021 (purple) — C++ port of
     spatial_v2_extended modID_second_derivatives.m (7th line of the data file)
  5. Case 1: Full SO AD codegen (magenta)
  6. Case 2a: AD over full FO codegen (blue)
  7. Case 2b: AD over mod FO codegen (red)

Data file format: one value per line, in microseconds, -1 = unavailable:
  FO, Full SO, Mod SO, Case1, Case2a, Case2b[, FoR2021]

Options:
  --id-dir / --fd-dir <dir>   timing data directories
  --codegen-id-dir / --codegen-fd-dir <dir>
                              take the CasADi codegen bars (Case 1/2a/2b) from this
                              directory wherever the main data has them as -1
                              (the codegen .so files are not rebuilt on every run)
  --suffix <s>                appended to the output file names
  --paper                     paper figure style (as in the arXiv draft): lambda^T titles,
                              Algo-numbered labels, single-column legend, 12x7 in
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rc

# Use mathtext (no LaTeX needed)
rc('text', usetex=False)
rc('font', family='serif', size=14)
rc('mathtext', fontset='cm')

MODEL_NAMES = ['double_pendulum', 'ur3_robot', 'hyq_f', 'atlas_f', 'talos_full_v2_f']
MODEL_LABELS = ['Double Pend (2)', r'UR$_3$ (6)', 'HyQ (18)', 'ATLAS (36)', 'Talos (50)']

# Order of the values in a data file.
SLOTS = ['fo', 'full_so', 'mod_so', 'case1', 'case2a', 'case2b', 'for2021',
         # branch-sparse FoR port (ID and FD), then FD only: step (c) by the modID_derivatives_simple pass
         'for_sparse', 'mod_so_pass', 'for2021_pass', 'for_sparse_pass']
CODEGEN_SLOTS = [3, 4, 5]


def read_timing_file(fpath):
    """Return the 7 slot values of one data file (NaN where missing or -1)."""
    vals = [np.nan] * len(SLOTS)
    if not os.path.exists(fpath):
        print(f"Warning: {fpath} not found, using NaN")
        return vals
    with open(fpath) as f:
        raw = [float(line.strip()) for line in f if line.strip()]
    if len(raw) >= 6:
        vals[:min(len(raw), len(SLOTS))] = raw[:len(SLOTS)]
    elif len(raw) == 4:
        # Legacy 4-line format: case3 (= Mod SO), case1, case2a, case2b
        vals[2], vals[3], vals[4], vals[5] = raw
    else:
        print(f"Warning: {fpath} has {len(raw)} lines, expected 6 or 7")
    return [v if v >= 0 else np.nan for v in vals]


def load_timing_data(data_dir, codegen_dir=None):
    """Load all models. Returns {slot: np.array over MODEL_NAMES}."""
    cols = {k: [] for k in SLOTS}
    for name in MODEL_NAMES:
        vals = read_timing_file(os.path.join(data_dir, name + '.txt'))
        if codegen_dir is not None:
            cg = read_timing_file(os.path.join(codegen_dir, name + '.txt'))
            for j in CODEGEN_SLOTS:
                if np.isnan(vals[j]):
                    vals[j] = cg[j]
        for k, v in zip(SLOTS, vals):
            cols[k].append(v)
    return {k: np.array(v, dtype=float) for k, v in cols.items()}


FOR2021_COLOR = '#6a3d9a'
PAPER_LEGEND_FONTSIZE = 20
# ylim top = max bar x this factor
PAPER_HEADROOM = {'ID': 3, 'FD': 3}  # legend sits above the axes

# Paper style: (slot, label, color) in the draft's bar order; the 2021 FoR bar sits with the
# analytical methods, before the AD ones. Since 2026-12-06 that bar is the branch-sparse port
# (slot for_sparse, O(Nd)); slot for2021 holds the previous port, kept for the text only.
PAPER_BARS = {
    'ID': [
        ('fo',      'Algorithm 1',                                        'cyan'),
        ('mod_so',  'Algorithm 2',                                        'green'),
        ('full_so', 'ID SO analytical',                                   'orange'),
        ('for_sparse', r'Hand-derived FoR($\lambda^T\tau$)',              FOR2021_COLOR),
        ('case1',   r'CasADi FoR($\lambda^T\tau$)',                       'magenta'),
        ('case2a',  r'AD($\lambda^T$ Alg. 1)',                             'blue'),
        ('case2b',  r'AD($\partial(\lambda^T\tau)/\partial \mathbf{x}$)',           'red'),
    ],
    'FD': [
        ('fo',      'Algorithm 1 + ID/FD chain rule',                     'cyan'),
        ('mod_so',  'Algorithm 2 + ID/FD chain rule',                     'green'),
        ('full_so', 'FD SO analytical',                                   'orange'),
        ('for_sparse', r'Hand-derived FoR($\lambda^T\tau$) + ID/FD chain rule', FOR2021_COLOR),
        ('case1',   r'CasADi FoR($\lambda^T\ddot{q}$)',                   'magenta'),
        ('case2a',  r'AD($\lambda^T$ FD FO)',                              'blue'),
        ('case2b',  r'AD($\partial(\lambda^T\ddot{q})/\partial \mathbf{x}$)',       'red'),
    ],
}


def plot_benchmark(data_dir, title_prefix, output_file, codegen_dir=None, ylim_max=None,
                   paper=False):
    """Create grouped bar chart for one benchmark (ID or FD)."""
    d = load_timing_data(data_dir, codegen_dir)

    fig, ax = plt.subplots(figsize=(12, 9) if paper else (10, 5.5))

    n_models = len(MODEL_NAMES)
    x = np.arange(n_models)

    # Derive short tag from title_prefix (e.g. "Modified ID" -> "ID", "Modified FD" -> "FD")
    tag = title_prefix.replace('Modified ', '')  # "ID" or "FD"

    bars = PAPER_BARS[tag] if paper else [
        ('fo',      'FO analytical',                         'cyan'),
        ('full_so', f'Full {tag} SO analytical (T-Ro)',      'orange'),
        ('mod_so',  f'Mod {tag} SO analytical (ours)',       'green'),
        ('for2021', 'Hand-derived FoR, 2021 (C++ port)',     FOR2021_COLOR),
        ('case1',   'Full SO AD codegen',                    'magenta'),
        ('case2a',  'AD over full FO codegen',               'blue'),
        ('case2b',  'AD over mod FO codegen',                'red'),
    ]
    bars = [b for b in bars if not np.all(np.isnan(d[b[0]]))]
    n_bars = len(bars)
    width = 0.78 / n_bars  # 6 bars -> 0.13, as in the original figures
    for j, (key, label, color) in enumerate(bars):
        ax.bar(x + (j - (n_bars - 1) / 2) * width, d[key], width, label=label, color=color)

    ax.set_xlabel(r'DOF ($n$)')
    ax.set_ylabel(r'Run-time ($\mu$s)')
    if paper:
        pass  # no title in paper style: the caption says it, and the legend sits above the axes
    else:
        ax.set_title(title_prefix + r' SO Derivatives: Timing Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(MODEL_LABELS)
    ax.set_yscale('log')
    all_vals = np.concatenate([d[b[0]] for b in bars])
    min_val = np.nanmin(all_vals[all_vals > 0])
    max_val = np.nanmax(all_vals)
    top = ylim_max if ylim_max is not None else max_val * (PAPER_HEADROOM[tag] if paper else 3)
    ax.set_ylim(min_val * 0.3, top)
    if paper:
        ax.legend(fontsize=PAPER_LEGEND_FONTSIZE, loc='lower center', bbox_to_anchor=(0.5, 1.01),
                  ncol=2, columnspacing=1.0, handlelength=1.5, borderaxespad=0.2, frameon=False)
        ax.tick_params(labelsize=PAPER_LEGEND_FONTSIZE - 2)
        ax.xaxis.label.set_size(PAPER_LEGEND_FONTSIZE)
        ax.yaxis.label.set_size(PAPER_LEGEND_FONTSIZE)
    else:
        ax.legend(fontsize=8, loc='upper left', ncol=2)
    ax.grid(True, which='both', axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_file, dpi=150)
    paper_pdf = output_file.replace('modID_SO_timing', 'lambdaT_ID_SO_timing')\
                           .replace('modFD_SO_timing', 'lambdaT_FD_SO_timing')\
                           .replace('.png', '.pdf')
    plt.savefig(paper_pdf)  # vector, paper filename
    print(f'Saved (paper): {paper_pdf}')
    print(f"Saved: {output_file}")
    plt.close()


def print_summary(data_dir, label, codegen_dir=None):
    """Print timing summary and speedups."""
    d = load_timing_data(data_dir, codegen_dir)
    heads = ['FO', 'Full SO', 'Mod SO', 'Case 1', 'Case 2a', 'Case 2b', 'FoR 2021',
             'FoR sp', 'Mod pass', 'FoR pass', 'FoRsp pass']

    def fmt(v):
        return f"{v:>10.2f}" if not np.isnan(v) else f"{'N/A':>10}"

    print(f"\n{'='*92}")
    print(f"  {label} SO Derivatives: Timing Summary (microseconds)")
    if codegen_dir is not None:
        print(f"  (codegen bars missing in {data_dir} taken from {codegen_dir})")
    print(f"{'='*92}")
    print(f"{'Model':<20}" + ''.join(f"{h:>10}" for h in heads))
    print('-'*92)
    for i, name in enumerate(MODEL_NAMES):
        print(f"{name:<20}" + ''.join(fmt(d[k][i]) for k in SLOTS))

    print(f"\nRatio to Mod SO analytical (ours):")
    print(f"{'Model':<20}" + ''.join(f"{h:>10}" for h in heads if h != 'Mod SO'))
    print('-'*82)
    for i, name in enumerate(MODEL_NAMES):
        def ratio(v):
            m = d['mod_so'][i]
            if np.isnan(v) or np.isnan(m) or m <= 0:
                return f"{'N/A':>10}"
            return f"{v/m:>9.1f}x"
        print(f"{name:<20}" + ''.join(ratio(d[k][i]) for k in SLOTS if k != 'mod_so'))


if __name__ == '__main__':
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # Default data directories
    id_dir = os.path.join(script_dir, 'data', 'modID_SO')
    fd_dir = os.path.join(script_dir, 'data', 'modFD_SO')
    codegen_id_dir = None
    codegen_fd_dir = None
    suffix = ''
    paper = False

    # Parse optional args for gcc/clang support
    args = sys.argv[1:]
    i = 0
    while i < len(args):
        if args[i] == '--id-dir' and i + 1 < len(args):
            id_dir = args[i + 1]
            i += 2
        elif args[i] == '--fd-dir' and i + 1 < len(args):
            fd_dir = args[i + 1]
            i += 2
        elif args[i] == '--codegen-id-dir' and i + 1 < len(args):
            codegen_id_dir = args[i + 1]
            i += 2
        elif args[i] == '--codegen-fd-dir' and i + 1 < len(args):
            codegen_fd_dir = args[i + 1]
            i += 2
        elif args[i] == '--paper':
            paper = True
            i += 1
        elif args[i] == '--suffix' and i + 1 < len(args):
            suffix = '_' + args[i + 1]
            i += 2
        else:
            i += 1

    if os.path.isdir(id_dir):
        plot_benchmark(id_dir, 'Modified ID',
                       os.path.join(script_dir, f'modID_SO_timing{suffix}.png'), codegen_id_dir,
                       paper=paper)
        print_summary(id_dir, 'Modified ID', codegen_id_dir)

    if os.path.isdir(fd_dir):
        plot_benchmark(fd_dir, 'Modified FD',
                       os.path.join(script_dir, f'modFD_SO_timing{suffix}.png'), codegen_fd_dir,
                       paper=paper)
        print_summary(fd_dir, 'Modified FD', codegen_fd_dir)
