# Experiment and output map

Table numbers refer to the current manuscript. Stable LaTeX labels are included for future renumbering.

| Manuscript location | Repository evidence | How to use it |
| --- | --- | --- |
| Table 1, tab:hyperparameters | configs/ and reference/ | Compare recorded settings with implementation defaults. |
| Table 2, tab:main_results | Dataset results_summary.csv files below | Select model and label_frac, then read AUROC and PR-AUC. |
| Table 3, tab:wilcoxon | Seven significance_tests.csv files under results/ | Match model, label fraction, and metric. |
| Table 4, tab:ablation_results | results/ablation/ plus benchmark summaries | Tracks 1–2 use full-label Approach 1 as reference. Track 3 uses Approach 1 at the matching budget. |
| Table 5, tab:complexity | results/operational/runtime_benchmark.csv and .json; seed42 timing files | Distinguish GPU-resident and end-to-end latency. |
| Table 6, tab:triage_profiles | reference/q1_operational_experiments.py | Profiling code is included. Per-record NPZ inputs and a separate centroid export are not included in this release. |
| Table 7, tab:missingness | results/operational/exp1_adversarial_missingness.csv and missingness_summary.json | Match model and zeroed subset; retain the seed-42 context. |
| Figure 4, fig:pr_auc | Benchmark summaries below | Lower-row aggregates are included. Seed-42 PR curves require separate prediction NPZ archives. |
| Figure 5, fig:triage | Profiling implementation above | Requires separate IEEE-CIS plot_data.npz and explainability_seed42.npz inputs. |

## Summary files and settings

Each linked configuration is an exported archived setting, with local paths removed.
A configuration file does not automatically override the launcher defaults.

| Summary | Configuration | Label fractions | Models |
| --- | --- | --- | --- |
| [results/ablation/monolithic/results_summary.csv](../results/ablation/monolithic/results_summary.csv) | Training variants identified by directory name and reference CLI switches | 1.0 | Attentive-SubTab(monolithic) |
| [results/ablation/no_attn_fusion/results_summary.csv](../results/ablation/no_attn_fusion/results_summary.csv) | Training variants identified by directory name and reference CLI switches | 1.0 | Attentive-SubTab(mean-pool) |
| [results/ablation/no_imb_weight/results_summary.csv](../results/ablation/no_imb_weight/results_summary.csv) | Training variants identified by directory name and reference CLI switches | 1.0 | Attentive-SubTab |
| [results/ablation/no_pretrain/results_summary.csv](../results/ablation/no_pretrain/results_summary.csv) | Training variants identified by directory name and reference CLI switches | 1.0 | Attentive-SubTab |
| [results/ablation/no_swap_noise/results_summary.csv](../results/ablation/no_swap_noise/results_summary.csv) | Training variants identified by directory name and reference CLI switches | 1.0 | Attentive-SubTab |
| [results/results_baf/results_baf_app1_100_percent/results_baf_app1_100_percent/results_summary.csv](../results/results_baf/results_baf_app1_100_percent/results_baf_app1_100_percent/results_summary.csv) | [configs/results_baf/results_baf_app1_100_percent/results_baf_app1_100_percent/config.json](../configs/results_baf/results_baf_app1_100_percent/results_baf_app1_100_percent/config.json) | 1.0 | Attentive-SubTab, catboost, hyphatia, lightgbm, scarf, tabnet, vime, xgboost |
| [results/results_baf/results_baf_app1_1_percent/results_summary.csv](../results/results_baf/results_baf_app1_1_percent/results_summary.csv) | [configs/results_baf/results_baf_app1_1_percent/config.json](../configs/results_baf/results_baf_app1_1_percent/config.json) | 0.01 | Attentive-SubTab, catboost, hyphatia, lightgbm, scarf, tabnet, vime, xgboost |
| [results/results_baf/results_baf_app1_5_percent/results_summary.csv](../results/results_baf/results_baf_app1_5_percent/results_summary.csv) | [configs/results_baf/results_baf_app1_5_percent/config.json](../configs/results_baf/results_baf_app1_5_percent/config.json) | 0.05 | Attentive-SubTab, catboost, hyphatia, lightgbm, scarf, tabnet, vime, xgboost |
| [results/results_baf/results_baf_app2_1_percent/results_baf_app2_1_percent/results_summary.csv](../results/results_baf/results_baf_app2_1_percent/results_baf_app2_1_percent/results_summary.csv) | [configs/results_baf/results_baf_app2_1_percent/results_baf_app2_1_percent/config.json](../configs/results_baf/results_baf_app2_1_percent/results_baf_app2_1_percent/config.json) | 0.01 | Attentive-SubTab |
| [results/results_baf/results_baf_app2_5_percent/results_baf_app2_5_percent/results_summary.csv](../results/results_baf/results_baf_app2_5_percent/results_baf_app2_5_percent/results_summary.csv) | [configs/results_baf/results_baf_app2_5_percent/results_baf_app2_5_percent/config.json](../configs/results_baf/results_baf_app2_5_percent/results_baf_app2_5_percent/config.json) | 0.05 | RiskGuided-Attentive-SubTab |
| [results/results_baf/results_baf_app3_1_percent/results_baf_app3_1_percent/results_summary.csv](../results/results_baf/results_baf_app3_1_percent/results_baf_app3_1_percent/results_summary.csv) | [configs/results_baf/results_baf_app3_1_percent/results_baf_app3_1_percent/config.json](../configs/results_baf/results_baf_app3_1_percent/results_baf_app3_1_percent/config.json) | 0.01 | RiskGuided-Graph-Attentive-SubTab |
| [results/results_baf/results_baf_app3_5_percent/results_baf_app3_5_percent/results_summary.csv](../results/results_baf/results_baf_app3_5_percent/results_baf_app3_5_percent/results_summary.csv) | [configs/results_baf/results_baf_app3_5_percent/results_baf_app3_5_percent/config.json](../configs/results_baf/results_baf_app3_5_percent/results_baf_app3_5_percent/config.json) | 0.05 | RiskGuided-Graph-Attentive-SubTab |
| [results/results_home_credit/results_home_credit_app1_100_percent/results_summary.csv](../results/results_home_credit/results_home_credit_app1_100_percent/results_summary.csv) | [configs/results_home_credit/results_home_credit_app1_100_percent/config.json](../configs/results_home_credit/results_home_credit_app1_100_percent/config.json) | 1.0 | Attentive-SubTab, catboost, hyphatia, lightgbm, scarf, tabnet, vime, xgboost |
| [results/results_home_credit/results_home_credit_app1_1_percent/results_summary.csv](../results/results_home_credit/results_home_credit_app1_1_percent/results_summary.csv) | [configs/results_home_credit/results_home_credit_app1_1_percent/config.json](../configs/results_home_credit/results_home_credit_app1_1_percent/config.json) | 0.01 | Attentive-SubTab, catboost, hyphatia, lightgbm, tabnet, xgboost |
| [results/results_home_credit/results_home_credit_app1_5_percent/results_summary.csv](../results/results_home_credit/results_home_credit_app1_5_percent/results_summary.csv) | [configs/results_home_credit/results_home_credit_app1_5_percent/config.json](../configs/results_home_credit/results_home_credit_app1_5_percent/config.json) | 0.05 | Attentive-SubTab, catboost, hyphatia, lightgbm, tabnet, xgboost |
| [results/results_home_credit/results_home_credit_app2_1_percent/results_summary.csv](../results/results_home_credit/results_home_credit_app2_1_percent/results_summary.csv) | [configs/results_home_credit/results_home_credit_app2_1_percent/config.json](../configs/results_home_credit/results_home_credit_app2_1_percent/config.json) | 0.01 | RiskGuided-Attentive-SubTab |
| [results/results_home_credit/results_home_credit_app2_5_percent/results_summary.csv](../results/results_home_credit/results_home_credit_app2_5_percent/results_summary.csv) | [configs/results_home_credit/results_home_credit_app2_5_percent/config.json](../configs/results_home_credit/results_home_credit_app2_5_percent/config.json) | 0.05 | RiskGuided-Attentive-SubTab |
| [results/results_home_credit/results_home_credit_app3_1_percent/results_summary.csv](../results/results_home_credit/results_home_credit_app3_1_percent/results_summary.csv) | [configs/results_home_credit/results_home_credit_app3_1_percent/config.json](../configs/results_home_credit/results_home_credit_app3_1_percent/config.json) | 0.01 | Graph-Attentive-SubTab, catboost, hyphatia, lightgbm, scarf, tabnet, vime, xgboost |
| [results/results_home_credit/results_home_credit_app3_5_percent/results_summary.csv](../results/results_home_credit/results_home_credit_app3_5_percent/results_summary.csv) | [configs/results_home_credit/results_home_credit_app3_5_percent/config.json](../configs/results_home_credit/results_home_credit_app3_5_percent/config.json) | 0.05 | Graph-Attentive-SubTab, catboost, hyphatia, lightgbm, scarf, tabnet, vime, xgboost |
| [results/results_ieee_cis/results_ieee_cis_app3_1_percent/results_summary.csv](../results/results_ieee_cis/results_ieee_cis_app3_1_percent/results_summary.csv) | [configs/results_ieee_cis/results_ieee_cis_app3_1_percent/config.json](../configs/results_ieee_cis/results_ieee_cis_app3_1_percent/config.json) | 0.01 | RiskGuided-Graph-Attentive-SubTab |
| [results/results_ieee_cis/results_ieee_cis_app3_5_percent/results_summary.csv](../results/results_ieee_cis/results_ieee_cis_app3_5_percent/results_summary.csv) | [configs/results_ieee_cis/results_ieee_cis_app3_5_percent/config.json](../configs/results_ieee_cis/results_ieee_cis_app3_5_percent/config.json) | 0.05 | RiskGuided-Graph-Attentive-SubTab, catboost, hyphatia, lightgbm, scarf, tabnet, vime, xgboost |
| [results/results_ieee_cis/results_v2_approach1_1_5_100/results_summary.csv](../results/results_ieee_cis/results_v2_approach1_1_5_100/results_summary.csv) | [configs/results_ieee_cis/results_v2_approach1_1_5_100/config.json](../configs/results_ieee_cis/results_v2_approach1_1_5_100/config.json) | 0.01, 0.05, 1.0 | Attentive-SubTab, catboost, hyphatia, lightgbm, scarf, tabnet, vime, xgboost |
| [results/results_ieee_cis/results_v3_approach_2_1_5_percent/results_summary.csv](../results/results_ieee_cis/results_v3_approach_2_1_5_percent/results_summary.csv) | [configs/results_ieee_cis/results_v3_approach_2_1_5_percent/config.json](../configs/results_ieee_cis/results_v3_approach_2_1_5_percent/config.json) | 0.01, 0.05 | RiskGuided-Attentive-SubTab |

## Coverage notes

The BAF app2 one-percent archive has risk_guided=false and is not an Approach 2 comparison in the manuscript.
Home Credit Approach 2 at five percent completed four seeds. Consult the matching archive before interpreting uncertainty.
Home Credit low-label SCARF and VIME rows are unavailable in the Approach 1 archives.
The graph configuration on Home Credit has risk guidance disabled.
The machine-readable companion EXPERIMENT_MAP.json lists each summary, model identifier, budget, and matching configuration.

## Release boundary

The listed files establish traceability to stored outputs. This release does not claim that every table has a complete regeneration workflow.
Raw datasets, checkpoints, and individual prediction archives are omitted. Obtain datasets through the providers listed in DATASETS.md.
