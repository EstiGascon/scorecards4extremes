"""
Scorecard for publications: like the 'smooth' scorecards of plot.py, but the cells only show the
difference in %, with larger fonts and the title close to the figure.

The names of the models can be replaced with model_names['fc1_display'] / ['fc2_display']. The file
name ends with "_paper".
"""
import matplotlib.pyplot as plt

import plot


def create_paper_heatmap(all_results, variable, output_dir, model_names, score_type='twMAE', season=None,
                         config=None):
    """all_results: as for plot.run_step9 (see save.load_results to read them from the CSV files)."""
    all_results = [{**r, 'results': {**r['results'], 'by_leadtime':
                                     plot.restrict_days(r['results']['by_leadtime'], config)}} for r in all_results]
    if not plot._has_score(all_results, score_type):
        print(f"  ⚠ {score_type} is not in all the results: no scorecard")
        return None
    threshold = plot.threshold_title(config, variable, all_results[0]['results']['by_leadtime'])
    title = (f"{score_type} - {plot.VARIABLE_NAMES.get(variable, variable)}{f' - {season}' if season else ''}"
             f"{threshold}\n{plot.models_title(model_names)}")
    fig = plot.scorecard_figure(all_results, score_type, title, plot.difference_label(model_names, score_type),
                                values_only=True, font_scale=1.4)
    saved = plot._save_figure(output_dir, f"heatmap_smooth_{score_type}_{variable}_{model_names['fc1_name']}_vs_"
                                          f"{model_names['fc2_name']}{f'_{season}' if season else '_all_conditions'}"
                                          f"_paper", config)
    plt.close(fig)
    print(f"    ✓ Saved: {saved}")
    return saved
