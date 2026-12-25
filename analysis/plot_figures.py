"""Reproduce the report figures from the reviewed public result exports."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / 'figures'
BLUE = '#0072B2'
ORANGE = '#D55E00'
GREEN = '#009E73'
GREY = '#9A9A9A'
PURPLE = '#CC79A7'

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 10.5,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.titleweight': 'bold', 'svg.fonttype': 'none',
    'savefig.facecolor': 'white', 'axes.axisbelow': True,
})


def read(name):
    return json.loads((ROOT / 'results' / name).read_bytes())


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    for ext in ('png', 'svg'):
        fig.savefig(FIG / f'{name}.{ext}', dpi=320, bbox_inches='tight')
    plt.close(fig)


def prediction():
    r = read('v105_complete_sequences.json')
    order = ['cubic', 'proper_A', 'proper_B', 'additive', 'receiver_A', 'receiver_B', 'symmetric']
    labels = ['Cubic (preselected)', 'Copy component A', 'Copy component B',
              'Additive', 'Receiver A', 'Receiver B', 'Symmetric']
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.5), gridspec_kw={'width_ratios': [2, 1]})
    y = np.arange(len(order))
    ax = axes[0]
    ax.barh(y - .17, [r['totals'][m]['first_token'] for m in order], .31,
            color='#C9DCE7', label='First token matches')
    ax.barh(y + .17, [r['totals'][m]['exact'] for m in order], .31,
            color=BLUE, label='Entire token sequence matches')
    for i, m in enumerate(order):
        ax.text(r['totals'][m]['exact'] + 1.4, i + .17,
                f"{r['totals'][m]['exact']}/128", va='center', fontsize=9)
    ax.set(yticks=y, yticklabels=labels, xlim=(0, 137), xlabel='Matching forecasts (128 dependent cases)')
    ax.invert_yaxis()
    ax.set_title('A correct first token can conceal answer failure', loc='left')
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(axis='x', alpha=.2)
    calls = [32, r['incremental_calls']['receiver_A']['model_calls'],
             r['incremental_calls']['cubic']['model_calls']]
    axes[1].barh([0, 1, 2], calls, color=[GREEN, BLUE, ORANGE])
    axes[1].set(yticks=[0, 1, 2], yticklabels=['Evaluate joint', 'Receiver A', 'Cubic'],
                xlabel='Incremental model calls', xlim=(0, 835))
    axes[1].invert_yaxis()
    for i, value in enumerate(calls):
        axes[1].text(value + 10, i, str(value), va='center')
    axes[1].set_title('No demonstrated cost advantage', loc='left')
    axes[1].grid(axis='x', alpha=.2)
    fig.suptitle('Prospective combined-model forecasts: V105 cohort 1', y=1.02, fontsize=15, weight='bold')
    fig.text(.01, -.055, '640 forecasts were locked before joint evaluation. Costs reuse shared caches and are not standalone timings.\n'
             'One common pretrained parent. The four-cohort family remains unevaluable after an unplanned futility stop.', fontsize=9)
    fig.tight_layout(w_pad=3.2)
    save(fig, '01_complete_answer_prediction')


def interventions():
    r = read('v110_interventions.json')
    names = ['unchanged', 'task_original_answer0_requested', 'matched_random_0',
             'calibration_only_head_bias', 'mean_task_replacement_requested']
    labels = ['Unchanged', 'Requested task direction', 'Additive random control',
              'Calibrated output bias', 'Whole-state task replacement']
    vals = np.array([[r['tables'][name][layout][task]['correct']
                      for layout in ('original', 'query_first')
                      for task in ('old_game', 'new_game')] for name in names])
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.2), gridspec_kw={'width_ratios': [1.6, 1]})
    ax = axes[0]
    im = ax.imshow(vals, vmin=0, vmax=32, cmap='cividis', aspect='auto')
    for i in range(len(names)):
        for j in range(4):
            ax.text(j, i, f'{vals[i,j]}/32', ha='center', va='center',
                    color='white' if vals[i,j] < 22 else '#17222C', fontsize=10)
    ax.set(xticks=range(4), xticklabels=['Facts first\nOLD', 'Facts first\nNEW', 'Query first\nOLD', 'Query first\nNEW'],
           yticks=range(5), yticklabels=labels)
    ax.set_title('Interventions did not supply selective rule execution', loc='left')
    fig.colorbar(im, ax=ax, shrink=.7, label='Complete correct answers /32')
    decoded = read('v110_decoding.json')['selected_case_flags']
    counts = [sum(r['all_four_bits'] for r in decoded),
              sum(r['direct_correct'] for r in decoded),
              sum(r['actual_complete_correct'] for r in decoded)]
    ax = axes[1]
    ax.bar([0, 1, 2], counts, color=[GREEN, GREY, ORANGE], width=.62)
    ax.set(xticks=[0, 1, 2], xticklabels=['All input bits\ndecoded', 'Direct answer\nprobe', 'Model answer'],
           ylim=(0, 70), ylabel='Correct cases /64')
    for i, value in enumerate(counts):
        ax.text(i, value + 1.3, f'{value}/64', ha='center')
    ax.set_title('Recoverable inputs are not executed rules', loc='left')
    ax.grid(axis='y', alpha=.2)
    fig.suptitle('Task binding and causal repair at one audited V110 endpoint', y=1.03, fontsize=15, weight='bold')
    fig.text(.01, -.055, 'All 17 conditions are retained in the public table. All WORLD answers were 64/64 in each layout.\n'
             'Decoding is retrospective, supervised and cross-scene within one layout. It supplies no neural repair or prevention claim.', fontsize=9)
    fig.tight_layout(w_pad=2.1)
    save(fig, '02_task_binding_and_interventions')


def ordering():
    r = read('v110_marker_ordering.json')
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for panel, color, offset in [('V110', BLUE, -.075), ('evidence_routing', ORANGE, .075)]:
        for x, layout in enumerate(('original', 'query_first')):
            values = [p['margin_difference'] for p in r['points'] if p['panel'] == panel and p['layout'] == layout]
            positions = x + offset + np.linspace(-.025, .025, len(values))
            ax.scatter(positions, values, color=color, s=58, marker='o' if panel == 'V110' else 's',
                       label=panel.replace('_', ' ') + ' panel' if x == 0 else None, alpha=.9)
    ax.axhline(0, color='#303030', linewidth=1)
    ax.set(xticks=[0, 1], xticklabels=['Facts before query', 'Query before facts'],
           xlim=(-.45, 1.45), ylim=(-1.1, 9.2),
           ylabel='Open-target margin minus Closed-target margin (logits)')
    ax.set_title('The failing layout reverses the decision ordering\non every tested NEW-rule conflict pair', loc='left', fontsize=14)
    ax.grid(axis='y', alpha=.2)
    ax.legend(loc='upper right', frameon=False)
    ax.annotate('8/8 differences below zero', xy=(1, -.44), xytext=(.55, 2.3),
                arrowprops=dict(arrowstyle='->', color='#303030'), fontsize=10)
    fig.text(.01, -.065, 'Eight pairs across two panels, one shared checkpoint. No independent-case confidence interval.\n'
             'A shared order-preserving score correction cannot make both answers correct in any reversed pair.', fontsize=9)
    fig.tight_layout()
    save(fig, '03_marker_ordering_limit')


def acquisition():
    r = read('citrine_acquisition.json')
    arms = ['ordinary', 'pairing_only', 'signed_tile']
    measures = [('active', 64, 'Active named rule', BLUE),
                ('named_original', 64, 'Original named rule', GREEN),
                ('world_retained', 40, 'WORLD retained', ORANGE),
                ('original_retained', 40, 'Old game retained', GREY)]
    fig, ax = plt.subplots(figsize=(10.4, 5.4))
    x = np.arange(3)
    width = .18
    for j, (key, denominator, label, color) in enumerate(measures):
        values = [r['arms'][a][key] for a in arms]
        pos = x + (j - 1.5) * width
        ax.bar(pos, np.array(values) / denominator * 100, width, color=color, label=label)
        for xx, value in zip(pos, values):
            ax.text(xx, 100 * value / denominator + 1.2, f'{value}/{denominator}',
                    ha='center', fontsize=9)
    ax.set(xticks=x, xticklabels=['Ordinary answer/EOS loss', 'Same-label pairing', 'Signed interaction loss'],
           ylabel='Complete correct answers (%)', ylim=(0, 112))
    ax.set_title('Changing the learning objective did not establish the intended rule', loc='left', fontsize=14)
    fig.legend(*ax.get_legend_handles_labels(), loc='lower center', ncol=2, frameon=False,
               bbox_to_anchor=(.5, 0))
    ax.grid(axis='y', alpha=.2)
    fig.text(.01, -.04, '96 matched updates per arm, seed 241201. All three frozen acquisition witnesses failed.\n'
             'All 128 named responses were identical across arms. Dependent treatments of one pretrained model.', fontsize=9)
    fig.tight_layout(rect=(0, .13, 1, 1))
    save(fig, '04_matched_acquisition_and_retention')


def curriculum():
    r = read('curriculum_acquisition.json')['arm']
    stages = ['before', 'step24', 'step56', 'after']
    x = [0, 24, 56, 96]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.9))
    ax = axes[0]
    for key, label, color in [('correct', 'Correct date answer', GREEN),
                              ('card_matches', 'Matches card shortcut', BLUE),
                              ('open_answers', 'Answers Open', ORANGE)]:
        y = [r['trajectory'][s]['date'][key] for s in stages]
        ax.plot(x, y, marker='o', linestyle='--', color=color, label=label, linewidth=1.8)
    ax.set(xticks=x, xlabel='Completed optimizer updates', ylabel='Cases /8', ylim=(-.3, 8.7))
    ax.set_title('Same accuracy, different computations', loc='left')
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(alpha=.2)
    ax.annotate('Card-only', (56, 8), (38, 8.25), fontsize=9)
    ax.annotate('All Open', (96, 8), (76, 8.25), fontsize=9)
    ax = axes[1]
    before = [39, 41, 40]
    after = [36, 64, 35]
    denominators = [64, 64, 40]
    q = np.arange(3)
    for offset, vals, label, color in [(-.18, before, 'Before', GREY), (.18, after, 'After', BLUE)]:
        ax.bar(q + offset, np.array(vals) / denominators * 100, .34, label=label, color=color)
        for pos, value, n in zip(q + offset, vals, denominators):
            ax.text(pos, 100 * value / n + 1.4, f'{value}/{n}', ha='center', fontsize=9)
    ax.set(xticks=q, xticklabels=['Active rule', 'Original rule', 'WORLD'],
           ylim=(0, 112), ylabel='Complete correct answers (%)')
    ax.set_title('No strict acquisition candidate', loc='left')
    ax.legend(loc='lower center', ncol=2, frameon=False)
    ax.grid(axis='y', alpha=.2)
    fig.suptitle('Component-first curriculum, seed 251225', y=1.03, fontsize=15, weight='bold')
    fig.text(.01, -.065, 'All plotted checkpoints were measured. Dashed segments are guides, not observations between checkpoints.\n'
             'Five WORLD regressions repeat one configuration across five layouts. This study differs from seed 241201 in data and supervision.', fontsize=9)
    fig.tight_layout(w_pad=2.5)
    save(fig, '05_curriculum_shortcut_trajectory')


def training_order():
    r = read('matched_training_order.json')
    metrics = [('active', 64, 'Active named rule'), ('original', 64, 'Original named rule'),
               ('world_retained', 40, 'WORLD retained'), ('old_game_retained', 40, 'Old game retained')]
    fig, ax = plt.subplots(figsize=(10.4, 5.2))
    x = np.arange(4)
    for offset, order, label, color in [(-.19, 'curriculum', 'Component-first curriculum', BLUE),
                                       (.19, 'shuffled', 'Same examples, shuffled order', ORANGE)]:
        vals = [r['arms'][order][key] for key, _, _ in metrics]
        ns = [n for _, n, _ in metrics]
        ax.bar(x + offset, np.array(vals) / ns * 100, .36, color=color, label=label)
        for pos, value, n in zip(x + offset, vals, ns):
            ax.text(pos, value / n * 100 + 1.5, f'{value}/{n}', ha='center', fontsize=10)
    ax.set(xticks=x, xticklabels=[label for _, _, label in metrics], ylim=(0, 113),
           ylabel='Complete correct answers (%)')
    ax.set_title('Same 128 named answers, different collateral damage', loc='left', fontsize=14)
    fig.legend(*ax.get_legend_handles_labels(), loc='lower center', frameon=False,
               bbox_to_anchor=(.5, 0))
    ax.grid(axis='y', alpha=.2)
    fig.text(.01, -.05, 'Exposure-matched 96-update runs, seed 251225. Retention regressions: 5/80 versus 35/80.\n'
             'These repeat 1 versus 7 configurations across five layouts. Neither arm acquired the intended rule.', fontsize=9)
    fig.tight_layout(rect=(0, .13, 1, 1))
    save(fig, '06_matched_training_order')


if __name__ == '__main__':
    prediction()
    interventions()
    ordering()
    acquisition()
    curriculum()
    training_order()
    print('Wrote six PNG and six SVG figures.')
