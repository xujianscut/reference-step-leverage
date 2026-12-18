"""Fig. 3: accuracy vs circuit evaluations, every arm from the same result files as the tables."""
import json, glob, sys, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
RES, OUT = sys.argv[1], sys.argv[2]
FLOOR = 3e-5
arms = [('base', 'GD $\\eta{=}0.01$ (reference)', '0.55', 1.4),
        ('gd0.3', 'GD $\\eta{=}0.3$', '#1f77b4', 1.4), ('adam', 'Adam $\\eta{=}0.1$', '#2ca02c', 1.4),
        ('lbfgs', 'L-BFGS', '#9467bd', 1.4), ('palqo', 'surrogate (released protocol)', '#d62728', 2.0),
        ('composite', 'surrogate, then its base', '#d62728', 1.0)]
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.0))
for ax, nq in zip(axes, (8, 20)):
    R = [json.load(open(f)) for f in sorted(glob.glob(f'{RES}/pal_n{nq}_e0.01_s*_pre2000_ep3000_o20_h1_t0_none.json'))]
    R = [r for r in R if 'adam' in r]
    R.sort(key=lambda r: r['args']['seed'] != 2025)   # seed 2025 drawn bold, as in the caption
    assert len(R) >= 3, f'n={nq}: only {len(R)} result files with baselines'
    for key, lab, col, lw in arms:
        for k, r in enumerate(R):
            c = r[key]['curve']; Es = r['Estar']
            x = [u for u, _ in c]; y = [max(e - Es, FLOOR) for _, e in c]
            # extend step curves to the last unit charged so plateaus are visible
            ax.step(x, y, where='post', color=col, lw=lw if k == 0 else 0.7, alpha=1 if k == 0 else 0.35,
                    ls='--' if key == 'composite' else '-', label=lab if k == 0 else None)
    ax.axhline(1e-3, color='k', ls=':', lw=0.9)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(left=3e2); ax.set_ylim(2e-5, 40)
    ax.set_xlabel('circuit evaluations'); ax.set_title(f'TFIM, $n={nq}$, {len(R)} seeds', fontsize=9, loc='left')
axes[0].set_ylabel(r'$E-E^\star$ (floored at $3\times10^{-5}$)')
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=7, loc='lower center', bbox_to_anchor=(0.5, 0.99), ncol=6, frameon=False, handlelength=1.8, columnspacing=1.0)
plt.tight_layout(); plt.savefig(f'{OUT}/fig_curves.pdf', bbox_inches='tight')
print('wrote', f'{OUT}/fig_curves.pdf')
