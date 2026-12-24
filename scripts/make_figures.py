# SPDX-License-Identifier: Apache-2.0
"""Render the charts in docs/figures from the committed result files.

    python scripts/make_figures.py            # writes docs/figures/*.png and *.svg

Every number drawn is read from a file in results/; nothing is simulated. A chart is skipped when its
result file is missing.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs' / 'figures'
BLUE, ORANGE, AQUA, GRAY, VIOLET = '#257de0', '#f47230', '#00b894', '#9a9a9a', '#7c5cd6'
INK, INK2, GRID = '#191919', '#5c5c5c', '#e6e6e6'
# Fixed meanings across charts.
SYSTEM = {'zero_shot': (GRAY, 'Prompt only'), 'one_shot': (VIOLET, 'Prompt with one example'), 'lora_r16': (BLUE, 'Fine-tuned (LoRA)'),
          'frontier': (ORANGE, 'Hosted frontier model')}
SELF, API = BLUE, ORANGE

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 10.5, 'axes.edgecolor': GRID, 'axes.linewidth': 1,
    'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK, 'axes.titlesize': 11.5,
    'axes.titleweight': 'bold', 'axes.titlecolor': INK, 'axes.titlelocation': 'left', 'axes.titlepad': 10,
    'figure.facecolor': 'white', 'axes.facecolor': 'white', 'svg.fonttype': 'none',
})


def load(name):
    path = ROOT / 'results' / name
    return json.loads(path.read_text()) if path.exists() else None


def clean(ax, grid_axis='x'):
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def left_title(fig, text, y=1.0, size=13.5):
    """Figure title aligned with the leftmost drawn element (tick labels included), not the axes frame."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [ax.get_tightbbox(renderer) for ax in fig.axes if ax.get_visible()]
    left = min(box.x0 for box in boxes if box is not None)
    x = fig.transFigure.inverted().transform((left, 0))[0]
    fig.suptitle(text, x=x, y=y, ha='left', fontsize=size, fontweight='bold', color=INK)
    return x


def note(fig, x, text, y=-0.02):
    fig.text(x, y, text, ha='left', va='top', fontsize=9, color=INK2, linespacing=1.45)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f'{name}.png', dpi=170, bbox_inches='tight')
    fig.savefig(OUT / f'{name}.svg', bbox_inches='tight')
    plt.close(fig)
    print('wrote', OUT / f'{name}.png')


def pct(x, digits=1):
    return f'{100 * x:.{digits}f}%'


def whisker(ax, x, low, high, horizontal=True, color=INK):
    """A 95% interval drawn as a thin line with small caps."""
    if horizontal:
        ax.plot([low, high], [x, x], color=color, linewidth=1.1, solid_capstyle='butt', zorder=4)
    else:
        ax.plot([x, x], [low, high], color=color, linewidth=1.1, solid_capstyle='butt', zorder=4)


def finetune_vs_prompt():
    quality = load('quality.json')
    if not quality:
        return
    us, ca = quality['sets']['us']['systems'], quality['sets']['ca']['systems']
    frontier = [(p.stem.replace('frontier_', ''), json.loads(p.read_text())) for p in sorted((ROOT / 'results').glob('frontier_*.json'))
                if 'full' not in p.stem]
    rows = [(k, SYSTEM[k][1], SYSTEM[k][0], us[k]) for k in ('zero_shot', 'one_shot', 'lora_r16') if k in us]
    rows += [('frontier', f'Hosted: {name}', ORANGE, block) for name, block in frontier[:1]]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 0.62 * len(rows) + 2.3), gridspec_kw={'width_ratios': [1.55, 1], 'wspace': 0.42})
    ax = axes[0]
    metrics = [('rouge1', 'ROUGE-1'), ('rouge2', 'ROUGE-2'), ('rougeL', 'ROUGE-L')]
    height = 0.8 / len(rows)
    for m, (metric, _) in enumerate(metrics):
        for i, (_, label, color, block) in enumerate(rows):
            y = m + (i - (len(rows) - 1) / 2) * height
            ax.barh(y, block[metric], height * 0.86, color=color, zorder=3)
            low, high = block[metric + '_ci']
            whisker(ax, y, low, high)
            ax.text(high + 0.006, y, f'{block[metric]:.3f}', va='center', fontsize=9, color=INK)
    ax.set_yticks(range(len(metrics)), [name for _, name in metrics])
    ax.invert_yaxis()
    ax.set_xlim(0, max(b[m + '_ci'][1] for _, _, _, b in rows for m, _ in metrics) * 1.16)
    ax.set_title(f"US Congressional bills ({quality['sets']['us']['n']} test bills)")
    ax.set_xlabel('F1 against the human summary (higher is better)')
    clean(ax)
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for _, _, color, _ in rows]

    ax = axes[1]
    pairs = [(k, SYSTEM[k][1], SYSTEM[k][0]) for k in ('zero_shot', 'lora_r16') if k in ca]
    for i, (k, label, color) in enumerate(pairs):
        for j, (name, block) in enumerate((('US bills', us), ('California bills', ca))):
            y = j + (i - 0.5) * 0.36
            ax.barh(y, block[k]['rougeL'], 0.32, color=color, zorder=3)
            whisker(ax, y, *block[k]['rougeL_ci'])
            ax.text(block[k]['rougeL_ci'][1] + 0.006, y, f"{block[k]['rougeL']:.3f}", va='center', fontsize=9, color=INK)
    ax.set_yticks([0, 1], ['US bills\n(tuned on these)', f"California bills\n(never seen, n={quality['sets']['ca']['n']})"])
    ax.invert_yaxis()
    ax.set_xlim(0, max(us[k]['rougeL_ci'][1] for k, _, _ in pairs) * 1.22)
    ax.set_title('Does it carry over? ROUGE-L')
    ax.set_xlabel('ROUGE-L')
    clean(ax)
    x = left_title(fig, 'Fine-tuning against prompting: the same small model, the same bills', y=1.13)
    fig.legend(handles, [label for _, label, _, _ in rows], loc='upper left', bbox_to_anchor=(x - 0.006, 1.07), ncol=len(rows), frameon=False,
               fontsize=10, handlelength=1.2, columnspacing=1.8)
    note(fig, x, f"SmolLM2-135M-Instruct. Fine-tuned: LoRA rank 16 on {us['lora_r16']['training_examples']} BillSum training bills. "
                 'Lines are 95% bootstrap intervals over test bills.\nThe same prompt, input length and decoding for every system. '
                 'Source: results/quality.json.', y=-0.03)
    save(fig, 'finetune_vs_prompt')


def learning_curve():
    quality, training = load('quality.json'), load('training.json')
    if not quality or not training:
        return
    us = quality['sets']['us']['systems']
    points = sorted((us[k]['training_examples'], us[k]) for k in ('zero_shot', 'lora_r16_s50', 'lora_r16_s100', 'lora_r16') if k in us)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.9), gridspec_kw={'wspace': 0.28})
    ax = axes[0]
    xs = [p[0] for p in points]
    ax.fill_between(xs, [p[1]['rougeL_ci'][0] for p in points], [p[1]['rougeL_ci'][1] for p in points], color=BLUE, alpha=0.13, linewidth=0)
    ax.plot(xs, [p[1]['rougeL'] for p in points], color=BLUE, linewidth=2, marker='o', markersize=7, markeredgecolor='white', markeredgewidth=1.5, zorder=3)
    for n, block in points:
        ax.annotate(f"{block['rougeL']:.3f}", (n, block['rougeL']), textcoords='offset points', xytext=(0, 11), ha='center', fontsize=9.5, color=INK)
    ax.fill_between(xs, [p[1]['rouge2_ci'][0] for p in points], [p[1]['rouge2_ci'][1] for p in points], color=AQUA, alpha=0.13, linewidth=0)
    ax.plot(xs, [p[1]['rouge2'] for p in points], color=AQUA, linewidth=2, marker='o', markersize=7, markeredgecolor='white', markeredgewidth=1.5, zorder=3)
    for n, block in points:
        ax.annotate(f"{block['rouge2']:.3f}", (n, block['rouge2']), textcoords='offset points', xytext=(0, -17), ha='center', fontsize=9.5, color=INK)
    ax.text(xs[-1] * 1.04, points[-1][1]['rougeL'], 'ROUGE-L', va='center', fontsize=10, color=INK, fontweight='bold')
    ax.text(xs[-1] * 1.04, points[-1][1]['rouge2'], 'ROUGE-2', va='center', fontsize=10, color=INK, fontweight='bold')
    ax.set_xticks(xs)
    ax.set_xlim(-xs[-1] * 0.06, xs[-1] * 1.24)
    ax.set_ylim(0, max(p[1]['rougeL_ci'][1] for p in points) * 1.2)
    ax.set_xlabel('Training bills seen')
    ax.set_ylabel('F1 on test bills')
    ax.set_title('Quality on held-out test bills')
    clean(ax, 'y')

    ax = axes[1]
    history = training['runs']['lora-r16']['history']
    seen = [h.get('examples_seen') or 0 for h in history]
    ax.plot(seen, [h['dev_loss'] for h in history], color=BLUE, linewidth=2, marker='o', markersize=4.5, zorder=3, label='Development bills')
    ax.plot(seen[1:], [h['train_loss'] for h in history[1:]], color=GRAY, linewidth=1.6, zorder=2, label='Training bills (mean of the last 100)')
    ax.set_xlabel('Training bills seen')
    ax.set_ylabel('Loss per summary token')
    ax.set_title('Loss during training')
    ax.legend(frameon=False, fontsize=9.5)
    clean(ax, 'y')
    x = left_title(fig, 'How much training data the adapter needs', y=1.05)
    run = training['runs']['lora-r16']
    note(fig, x, f"LoRA rank 16, constant learning rate, so each point is what a shorter run would give. {run['train_minutes']:.0f} minutes of training "
                 f"on {run['threads']} CPU threads in total.\nShaded band: 95% bootstrap interval. Sources: results/quality.json, results/training.json.", y=-0.06)
    save(fig, 'learning_curve')


def training_method():
    quality, training, speed = load('quality.json'), load('training.json'), load('train_speed.json')
    if not quality or not training or not speed:
        return
    us = quality['sets']['us']['systems']
    rows = [(q, r, label) for q, r, label in (('lora_r4', 'lora-r4', 'LoRA rank 4'), ('lora_r16_s100', 'lora-r16', 'LoRA rank 16'),
                                              ('full', 'full', 'Full fine-tuning')) if q in us and r in training['runs']]
    if len(rows) < 3:
        return
    colors = {'lora_r4': '#8fbcf0', 'lora_r16_s100': BLUE, 'full': INK2}
    fig, axes = plt.subplots(1, 5, figsize=(14.6, 2.7), gridspec_kw={'wspace': 0.22, 'width_ratios': [1.3, 1, 1, 1, 1]})
    ys = range(len(rows))
    ax = axes[0]
    for y, (q, r, label) in zip(ys, rows):
        ax.barh(y, us[q]['rougeL'], 0.56, color=colors[q], zorder=3)
        whisker(ax, y, *us[q]['rougeL_ci'])
        ax.text(us[q]['rougeL_ci'][1] + 0.006, y, f"{us[q]['rougeL']:.3f}", va='center', fontsize=9.5, color=INK)
    ax.set_xlim(0, max(us[q]['rougeL_ci'][1] for q, _, _ in rows) * 1.25)
    ax.set_yticks(ys, [label for _, _, label in rows])
    ax.set_title('ROUGE-L on test bills')
    panels = [(lambda r: training['runs'][r]['trainable_parameters'] / 1e6, 'Weights trained', lambda v: f'{v:.1f}M'),
              (lambda r: training['runs'][r]['artifact_mb'], 'Size of what you ship', lambda v: f'{v:.0f} MB'),
              (lambda r: speed['methods'][r]['seconds_per_bill'], 'Training time per bill', lambda v: f'{v:.1f} s'),
              (lambda r: speed['methods'][r]['peak_memory_mb'] / 1024, 'Peak training memory', lambda v: f'{v:.1f} GB')]
    for ax, (value, title, fmt) in zip(axes[1:], panels):
        values = [value(r) for _, r, _ in rows]
        for y, (q, r, label), v in zip(ys, rows, values):
            ax.barh(y, v, 0.56, color=colors[q], zorder=3)
            ax.text(v + max(values) * 0.03, y, fmt(v), va='center', fontsize=9.5, color=INK)
        ax.set_xlim(0, max(values) * 1.45)
        ax.set_yticks(ys, [''] * len(rows))
        ax.set_xticks([])
        ax.set_title(title)
    for ax in axes:
        ax.invert_yaxis()
        clean(ax)
    for ax in axes[1:]:
        ax.grid(False)
    x = left_title(fig, 'Training method: what each one scores, trains, ships and costs', y=1.13)
    seen = training['runs']['lora-r4']['examples_seen']
    note(fig, x, f'Same base model, same {seen} training bills in the same order, same number of bills per step. Learning rates are common defaults '
                 '(2e-4 for adapters, 5e-5 for full fine-tuning), not tuned; one seed.\nTime and memory were measured separately, '
                 'eight steps per method, one bill of about 1,000 tokens per step. QLoRA (4-bit base) needs a GPU and was not run. '
                 'Sources: results/quality.json, training.json, train_speed.json.', y=-0.1)
    save(fig, 'training_method')


def quantization():
    quant = load('quantization.json')
    if not quant:
        return
    levels = quant['levels']
    names = list(levels)
    ys = range(len(names))
    fig, axes = plt.subplots(1, 4, figsize=(13.2, 0.5 * len(names) + 1.5), gridspec_kw={'wspace': 0.2, 'width_ratios': [1, 1.25, 1, 1]})
    ax = axes[0]
    sizes = [levels[n]['file_mb'] for n in names]
    ax.barh(ys, sizes, 0.6, color=GRAY, zorder=3)
    for i, value in enumerate(sizes):
        ax.text(value + max(sizes) * 0.02, i, f'{value:.0f} MB', va='center', fontsize=9.5, color=INK)
    ax.set_xlim(0, max(sizes) * 1.3)
    ax.set_yticks(ys, [f"{n}  ({levels[n]['bits_per_weight']:.1f} bits)" for n in names])
    ax.set_title('File size')

    ax = axes[1]
    reference = levels[names[0]]['rougeL']
    ax.axvline(reference, color=GRAY, linewidth=1, linestyle=(0, (3, 3)), zorder=1)
    for i, n in enumerate(names):
        whisker(ax, i, *levels[n]['rougeL_ci'], color=INK2)
        ax.plot([levels[n]['rougeL']], [i], 'o', color=BLUE, markersize=8, markeredgecolor='white', markeredgewidth=1.5, zorder=5)
        ax.text(levels[n]['rougeL_ci'][1] + 0.006, i, f"{levels[n]['rougeL']:.3f}", va='center', fontsize=9.5, color=INK)
    ax.set_xlim(min(levels[n]['rougeL_ci'][0] for n in names) - 0.03, max(levels[n]['rougeL_ci'][1] for n in names) + 0.045)
    ax.set_title('ROUGE-L vs human summary')

    ax = axes[2]
    agree = [levels[n]['agreement_with_f16_rougeL'] for n in names]
    ax.barh(ys, agree, 0.6, color=AQUA, zorder=3)
    for i, value in enumerate(agree):
        ax.text(value + 0.02, i, f'{value:.2f}', va='center', fontsize=9.5, color=INK)
    ax.set_xlim(0, 1.2)
    ax.set_title('Overlap with 16-bit output')

    ax = axes[3]
    speed = [levels[n]['generation_tokens_per_second'] or 0 for n in names]
    ax.barh(ys, speed, 0.6, color=VIOLET, zorder=3)
    for i, value in enumerate(speed):
        ax.text(value + max(speed) * 0.02, i, f'{value:.0f}', va='center', fontsize=9.5, color=INK)
    ax.set_xlim(0, max(speed) * 1.18)
    ax.set_title('Tokens per second')
    for i, ax in enumerate(axes):
        ax.set_ylim(len(names) - 0.4, -0.6)                 # the same rows in every panel
        clean(ax)
        if i:
            ax.set_yticks(ys, [''] * len(names))
        if i != 1:
            ax.set_xticks([])
            ax.grid(False)
    x = left_title(fig, 'Quantization trade-off: the fine-tuned model at seven precisions', y=1.03)
    note(fig, x, f"{quant['n']} test bills per level, llama.cpp on {quant['environment']['cpu_threads']} CPU threads. Bits per weight are file size over parameter count; "
                 'in a model this small the embedding table, kept at higher precision, is a large share.\nDashed line: the 16-bit score. Whiskers: 95% bootstrap intervals. '
                 'Overlap: ROUGE-L between a level\'s summaries and the 16-bit model\'s. Source: results/quantization.json.', y=-0.02)
    save(fig, 'quantization')


def serving():
    result = load('serving.json')
    if not result:
        return
    runs = result['runs']
    slots = sorted({r['slots'] for r in runs})
    shade = dict(zip(slots, ['#9a9a9a', '#8fbcf0', BLUE, '#0d4a94']))
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.8), gridspec_kw={'wspace': 0.3})
    panels = [(lambda r: r['output_tokens_per_second'], 'Throughput', 'Generated tokens per second, all clients'),
              (lambda r: r['ttft_s']['p95'], 'Time to first token, P95', 'Seconds'),
              (lambda r: r['latency_s']['p95'], 'Total latency, P95', 'Seconds')]
    for ax, (value, title, ylabel) in zip(axes, panels):
        for s in slots:
            series = sorted((r['concurrency'], value(r)) for r in runs if r['slots'] == s)
            ax.plot([c for c, _ in series], [v for _, v in series], color=shade[s], linewidth=2, marker='o', markersize=6.5, markeredgecolor='white',
                    markeredgewidth=1.3, label=f"{s} slot{'s' if s > 1 else ''}", zorder=3)
        ax.set_xscale('log', base=2)
        ticks = sorted({r['concurrency'] for r in runs})
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.minorticks_off()
        ax.set_ylim(0, None)
        ax.set_xlabel('Clients sending requests at once')
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        clean(ax, 'y')
    axes[0].legend(frameon=False, fontsize=9.5, title='Server request slots', title_fontsize=9.5, loc='lower right')
    x = left_title(fig, 'Serving under load: request slots against waiting time', y=1.05)
    note(fig, x, f"llama.cpp server, fine-tuned model at 4-bit (Q4_K_M), {result['environment']['cpu_threads']} CPU threads, {result['requests_per_run']} requests per point, "
                 f"up to {result['max_tokens']} new tokens each, prompt cache off.\nWith one slot requests wait in line; with several they are decoded "
                 'together in one batch. Source: results/serving.json.', y=-0.07)
    save(fig, 'serving')


def kv_cache():
    result = load('kv_cache.json')
    if not result:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.7), gridspec_kw={'wspace': 0.42, 'width_ratios': [1.35, 1]})
    ax = axes[0]
    for cached, color, label in ((False, GRAY, 'KV cache off: recompute everything per token'), (True, BLUE, 'KV cache on')):
        series = sorted((r['new_tokens'], r['seconds']) for r in result['within_request'] if r['kv_cache'] == cached)
        ax.plot([n for n, _ in series], [s for _, s in series], color=color, linewidth=2, marker='o', markersize=6.5, markeredgecolor='white',
                markeredgewidth=1.3, label=label, zorder=3)
        for n, s in series:
            ax.annotate(f'{s:.1f} s', (n, s), textcoords='offset points', xytext=(0, 8), ha='center', fontsize=9, color=INK)
    ax.set_xticks(sorted({r['new_tokens'] for r in result['within_request']}))
    ax.set_ylim(0, max(r['seconds'] for r in result['within_request']) * 1.25)
    ax.set_xlim(8, 70)
    ax.set_xlabel('Tokens generated')
    ax.set_ylabel('Seconds for the whole answer')
    prompt = result['within_request'][0]['prompt_tokens']
    ax.set_title(f'Inside one request ({prompt:.0f}-token prompt, PyTorch)')
    ax.legend(frameon=False, fontsize=9.5, loc='upper left')
    clean(ax, 'y')

    ax = axes[1]
    rows = sorted(result['across_requests'], key=lambda r: r['prompt_cache'])
    for i, r in enumerate(rows):
        ax.barh(i, r['ttft_p50_s'], 0.5, color=BLUE if r['prompt_cache'] else GRAY, zorder=3)
        ax.text(r['ttft_p50_s'] + max(x['ttft_p50_s'] for x in rows) * 0.03, i, f"{r['ttft_p50_s']:.2f} s", va='center', fontsize=9.5, color=INK)
    ax.set_yticks(range(len(rows)), ['Prompt cache off' if not r['prompt_cache'] else f"Prompt cache on:\n{r['cached_tokens']:.0f} of {r['prompt_tokens']:,.0f}\ntokens reused"
                                      for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, max(r['ttft_p50_s'] for r in rows) * 1.3)
    ax.set_xlabel('Time to first token, median (s)')
    ax.set_title('Across requests that share a prefix (llama.cpp)')
    clean(ax)
    x = left_title(fig, 'What the KV cache buys', y=1.06)
    note(fig, x, 'Left: the same greedy generation with and without stored keys and values. Right: requests whose prompt starts with the same\n'
                 'instructions and worked example; with the cache only the new part of the prompt is processed. Source: results/kv_cache.json.', y=-0.07)
    save(fig, 'kv_cache')


def cost_crossover():
    result = load('cost.json')
    if not result:
        return
    machines = result['machines']
    fig, axes = plt.subplots(1, len(machines), figsize=(6.3 * len(machines), 4.0), gridspec_kw={'wspace': 0.3})
    titles = {'measured': 'The CPU machine that was load-tested (135M model)', 'gpu_assumed': 'One rented GPU, 2 to 4B model on vLLM (assumed)'}
    api_name = 'claude-sonnet-5-6'
    for ax, (key, machine) in zip(axes, machines.items()):
        curve = machine['apis'][api_name]['curve']
        xs = [p['requests'] for p in curve]
        flat = curve[0]['self_hosted']
        ax.step(xs, [p['self_hosted'] for p in curve], where='post', color=SELF, linewidth=2, zorder=3)
        ax.plot(xs, [p['api'] for p in curve], color=API, linewidth=2, zorder=3)
        cross = machine['apis'][api_name]['crossover_requests_per_month']
        top = max(max(p['api'], p['self_hosted']) for p in curve)
        if cross:
            y = cross * machine['apis'][api_name]['cost_per_request']
            ax.plot([cross, cross], [0, y], color=INK, linewidth=1, linestyle=(0, (2, 3)), zorder=2)
            ax.plot([cross], [y], 'o', color=INK, markersize=7, markeredgecolor='white', markeredgewidth=1.5, zorder=5)
            ax.text(cross + xs[-1] * 0.025, flat * 0.47, f'crossover: {cross:,.0f} requests a month\n({cross / 30.4:,.0f} a day)', va='center', fontsize=9.5,
                    color=INK, linespacing=1.4)
        ax.text(xs[-1], curve[-1]['api'], '  Hosted API', va='center', fontsize=10, color=INK, fontweight='bold')
        ax.text(xs[-1], curve[-1]['self_hosted'], '  Self-hosted', va='center', fontsize=10, color=INK, fontweight='bold')
        ax.text(xs[-1], curve[-1]['self_hosted'] - top * 0.07, f"  flat up to {machine['capacity_requests_per_month'] / 1e6:.1f}M a month", va='center',
                fontsize=9, color=INK2)
        ax.set_xlim(0, xs[-1] * 1.34)
        ax.set_ylim(0, top * 1.08)
        ax.xaxis.set_major_formatter(lambda v, _: f'{v / 1e6:.1f}M' if v >= 1e6 else f'{v / 1e3:.0f}k' if v else '0')
        ax.yaxis.set_major_formatter(lambda v, _: f'\\${v:,.0f}')
        ax.set_xlabel('Requests per month')
        ax.set_ylabel('Cost per month')
        ax.set_title(f"{titles.get(key, key)}\n\\${machine['hourly_price']:.2f} per hour, {machine['requests_per_second']:.2f} requests/s "
                     f"({machine['throughput']})", fontsize=10.5)
        clean(ax, 'y')
    x = left_title(fig, f'Volume crossover against {api_name} at list price', y=1.09)
    w = result['workload']
    note(fig, x, f"Workload: {w['input_tokens']:.0f} prompt and {w['output_tokens']:.0f} generated tokens per request (measured on the test bills). "
                 f"API prices checked {result['api_prices_checked']}. Machine prices are assumptions; {result['utilisation']:.0%} utilisation.\n"
                 'The self-hosted cost is flat until the machine is full. The two sides are only comparable if the small model is good enough for the task. '
                 'Source: results/cost.json.', y=-0.06)
    save(fig, 'cost_crossover')


def crossover_table():
    result = load('cost.json')
    if not result:
        return
    machines = result['machines']
    apis = [a for a in next(iter(machines.values()))['apis'] if 'batch' not in a]
    fig, ax = plt.subplots(figsize=(10.4, 0.5 * len(apis) * len(machines) + 1.2))
    colors = {'measured': SELF, 'gpu_assumed': '#0d4a94'}
    labels = {'measured': 'CPU machine, 135M model (throughput measured)', 'gpu_assumed': 'Rented GPU, 2 to 4B model (throughput assumed)'}
    height = 0.8 / len(machines)
    top = max(m['apis'][a]['crossover_requests_per_month'] or 0 for m in machines.values() for a in apis)
    for i, a in enumerate(apis):
        for j, (key, machine) in enumerate(machines.items()):
            y = i + (j - (len(machines) - 1) / 2) * height
            cross = machine['apis'][a]['crossover_requests_per_month']
            if cross:
                ax.barh(y, cross, height * 0.84, left=100, color=colors[key], zorder=3)
                ax.text(cross * 1.15, y, f'{cross:,.0f} a month  ({cross / 30.4:,.0f} a day)', va='center', fontsize=9.5, color=INK)
            else:
                ax.plot([100], [y], marker='|', color=colors[key], markersize=14, markeredgewidth=3, zorder=3)
                ax.text(135, y, 'never: the API costs less per request than this machine running full', va='center', fontsize=9.5, color=INK2)
    ax.set_xscale('log')
    ax.set_xlim(100, top * 90)
    ax.set_yticks(range(len(apis)), [f"{a}\n\\${machines[next(iter(machines))]['apis'][a]['cost_per_request']:.5f} per request" for a in apis])
    ax.invert_yaxis()
    ax.set_xlabel('Requests per month above which self-hosting costs less (log scale)')
    clean(ax)
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[k]) for k in machines]
    x = left_title(fig, 'The crossover depends on which hosted model you would otherwise use', y=1.12)
    fig.legend(handles, [labels[k] for k in machines], frameon=False, fontsize=10, loc='upper left', bbox_to_anchor=(x - 0.006, 1.04), ncol=2,
               handlelength=1.2, columnspacing=1.8)
    note(fig, x, f"Machine prices are assumptions: \\${machines['measured']['hourly_price']:.2f} per hour for the CPU machine, "
                 f"\\${machines['gpu_assumed']['hourly_price']:.2f} for the GPU; {result['utilisation']:.0%} utilisation. "
                 'Hosted prices are list prices per request for this workload.\nShorter bars favour self-hosting. Source: results/cost.json.', y=-0.08)
    save(fig, 'crossover_by_model')


if __name__ == '__main__':
    for chart in (finetune_vs_prompt, learning_curve, training_method, quantization, serving, kv_cache, cost_crossover, crossover_table):
        chart()
