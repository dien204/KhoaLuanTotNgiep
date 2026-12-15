# Curated experimental results

The files in this folder are compact, reviewer-friendly extracts from the final report and stored notebook outputs. They do not replace the official tables in the thesis.

## Tables

- `model_comparison.csv`: global test quality and T4 forward speed.
- `source_balanced_accuracy.csv`: source-wise Balanced Accuracy and weakest-source result.
- `deployment_metrics.csv`: parameters, checkpoint size and probability-quality metrics.
- `bootstrap_summary.csv`: grouped bootstrap confidence intervals.
- `paired_bootstrap_differences.csv`: paired differences between selected models.
- `dataset_summary.csv`: final split and class counts.

## Figures

The figures cover the Global-Local-Color architecture, 216D descriptor, model ranking, source robustness, deployment trade-off, calibration, DINOv2 confusion matrix, grouped bootstrap uncertainty and Android interface.

Quality metrics are percentages. FPS is forward-only on a Tesla T4 with batch size 1 and excludes preprocessing. Confidence intervals are based on fixed checkpoints, not repeated training seeds.
