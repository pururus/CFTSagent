"""Графики подбора и переноса для трёх метрик на общих K."""

import json
from textwrap import fill

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import numpy as np

from experiments.evaluation import CUTOFFS


PARAMETER_LABELS = {
    'aggregation': 'agg',
    'api_neighbor_k': 'api_k',
    'api_neighbor_weighting': 'api_w',
    'batch_size': 'b_s',
    'clustering': 'cl',
    'count_transform': 'c_t',
    'encoder_batch_size': 'e_b_s',
    'epochs': 'ep',
    'hard_pool_size': 'h_p_s',
    'learning_rate': 'lr',
    'max_length': 'max_l',
    'min_samples': 'min_s',
    'n_families': 'n_f',
    'n_neighbors': 'n_n',
    'negative_sampling': 'neg_s',
    'negatives_per_positive': 'n_p_p',
    'neighbor_weighting': 'n_w',
    'positive_weight': 'p_w',
    'projection_dim': 'p_dim',
    'query_instruction': 'q_i',
    'regularization': 'reg',
    'temperature': 'temp',
}
STYLES = ('-', '--', '-.', ':')


def _parameters(row):
    config = {**json.loads(row.fit_config), **json.loads(row.inference_config)}
    if 'api_neighbor_k' in config:
        config.setdefault('api_neighbor_weighting', 'uniform')
    return config


def _parameter_label(config, keys):
    labels = []
    for key in keys:
        value = config.get(key, '—')
        if key == 'query_instruction' and key in config:
            value = int(bool(value))
        labels.append(f'{PARAMETER_LABELS.get(key, key)}={value}')
    return fill(', '.join(labels), width=64, break_long_words=False, break_on_hyphens=False)


def _winner_label(config, validation_source):
    parameters = _parameter_label(config, sorted(config))
    return '\n'.join(part for part in (f'Выбран на {validation_source}', parameters) if part)


def save_k_plot(path, context, title, draw, *, legend_columns=1):
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.8), layout='constrained')
    try:
        for axis, metric in zip(axes, ('NDCG', 'Recall', 'FullCoverage'), strict=True):
            handles = draw(axis, metric)
            axis.set(xlabel='K', ylabel=f'{metric}@K', xticks=CUTOFFS,
                     xlim=(min(CUTOFFS) - .5, max(CUTOFFS) + .5), ylim=(0, 1))
            axis.grid(alpha=.22)
        figure.suptitle(f'{context}\n{title}', fontsize=12)
        if legend_columns == 1:
            axes[-1].legend(handles=handles, loc='center left', bbox_to_anchor=(1.01, .5),
                            frameon=False, fontsize=8)
        else:
            figure.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, 0),
                          ncol=legend_columns, frameon=False, fontsize=8)
        figure.savefig(path, dpi=180, facecolor='white', bbox_inches='tight')
    finally:
        plt.close(figure)


def _draw_configurations(axis, frame, configs, metric, best_id, validation_source):
    values = frame[[f'{metric}@{k}' for k in CUTOFFS]].to_numpy()
    best = frame['trial_id'].eq(best_id).to_numpy()
    colors = plt.get_cmap('tab20').colors
    if len(frame) <= 16:
        keys = sorted({key for config in configs for key in config})
        varied = [key for key in keys if len({config.get(key) for config in configs}) > 1]
        for i, config in enumerate(configs):
            label = (_winner_label(config, validation_source) if best[i]
                     else _parameter_label(config, varied or keys))
            axis.plot(CUTOFFS, values[i], color=colors[i], linestyle=STYLES[i % len(STYLES)],
                      marker='o', linewidth=2.5 if best[i] else 1.15, zorder=4 if best[i] else 2,
                      label=label)
        return axis.lines

    objectives = {}
    for i, config in enumerate(configs):
        loss = config.get('loss', '').upper()
        objective = f'BPR/{config["negative_sampling"]}' if loss == 'BPR' else loss
        objectives.setdefault(objective or 'Все конфигурации', []).append(i)
    handles = []
    for i, (objective, rows) in enumerate(objectives.items()):
        color = colors[2 * (i % 10)]
        segments = np.stack((np.broadcast_to(CUTOFFS, (len(rows), len(CUTOFFS))),
                             values[rows]), axis=-1)
        axis.add_collection(LineCollection(segments, colors=color, alpha=.22, linewidths=.85))
        handles.append(Line2D([], [], color=color, label=f'{objective} ({len(rows)})'))
    for i in np.flatnonzero(best):
        line, = axis.plot(CUTOFFS, values[i], color='#242424', marker='o', linewidth=2.4,
                          label=_winner_label(configs[i], validation_source))
        handles.append(line)
    return handles


def save_best_plot(best, path, *, context, validation_source='ToolLens validation'):
    """Показать Popularity и замороженные конфигурации с параметрами в легенде."""
    labels = []
    for row in best.itertuples(index=False):
        config = _parameters(row)
        parameters = _parameter_label(config, sorted(config))
        labels.append(f'{row.model}\n{parameters}' if parameters else row.model)

    def draw(axis, metric):
        columns = [f'{metric}@{k}' for k in CUTOFFS]
        colors = plt.get_cmap('tab20').colors
        for index, (_, row) in enumerate(best.iterrows()):
            color = colors[2 * (index % 10) + (index // 10) % 2]
            marker = ('o', 's', '^', 'D')[index % 4]
            axis.plot(CUTOFFS, row[columns].to_numpy(dtype=float), color=color,
                      marker=marker, label=labels[index])
        return axis.lines

    save_k_plot(path, context, f'Лучшие конфигурации по {validation_source}', draw, legend_columns=3)


def save_search_plots(result, hybrids, directory, *, context, semantic_model,
                      validation_source='ToolLens validation'):
    """Сохранить графики успешных trials, выбранных конфигураций и гибридов."""
    directory.mkdir(parents=True, exist_ok=True)
    families = result['trials'].loc[lambda frame: frame['status'].eq('ok')]
    best = result['best']
    best_ids = best.set_index('model')['trial_id']
    hybrid_curves = hybrids.loc[hybrids['model'].str.contains(' + ', regex=False)].copy()
    # Сводка validation обозначает выбранный семантический компонент как BGE.
    hybrid_curves['model'] = hybrid_curves['model'].str.replace(
        r'^BGE \+ ', f'{semantic_model} + ', regex=True,
    )

    for model, frame in families.groupby('model', sort=False):
        if model == 'Popularity':
            continue
        slug = model.lower().replace('/', '-').replace(' + ', ' ').replace(' ', '-')
        configs = [_parameters(row) for row in frame.itertuples(index=False)]
        best_id = best_ids.get(model)
        save_k_plot(
            directory / f'{slug}.png', context, f'{model} · n={len(frame)}',
            lambda axis, metric: _draw_configurations(axis, frame, configs, metric,
                                                       best_id, validation_source),
        )

    if not best.empty:
        save_best_plot(best, directory / 'best.png', context=context, validation_source=validation_source)

    if not hybrid_curves.empty:
        def draw_hybrids(axis, metric):
            points = hybrid_curves.loc[
                hybrid_curves['metric'].eq(metric) & hybrid_curves['k'].isin(CUTOFFS)
            ]
            for model, frame in points.groupby('model', sort=False):
                frame = frame.sort_values('k')
                axis.plot(frame['k'], frame['value'], marker='o', label=model)
            return axis.lines

        save_k_plot(directory / 'hybrids.png', context, 'Гибриды', draw_hybrids)
