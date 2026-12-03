# Fed-S-PBNP manuscript V8

This directory maps the main and supplementary displays to frozen cohort aggregates. The companion Python package exposes task and engineering experiments on caller-supplied frozen features. See also the [core framework and synthetic demonstration](../../neuroprivacy/fed_spbnp/README.md).

## Rebuild the figures and tables

From the repository root, use Python 3.10 or 3.11.

~~~sh
python -m pip install -r experiments/manuscript_v8/requirements.txt
python experiments/manuscript_v8/source/make_figures.py
python experiments/manuscript_v8/source/render_cross.py
python experiments/manuscript_v8/source/render_revision.py
~~~

The scripts create Figs. 1–6 and S1–S6 in PDF, SVG and PNG, and regenerate derived tables in the ignored local `build/` directory. Set `FED_S_PBNP_OUTPUT` to use a different output directory. [Table fragments](tables/) preserve the manuscript values, including the historical cohort-specific tables. The renderers use aggregate JSON and CSV only. The cross-representation renderer verifies the SHA-256 of each selection file before using its results.

## Experiment map

| Paper results | Frozen evidence | Public code |
| --- | --- | --- |
| Main task comparisons, history substitution, development rank, ridge and scalar settings, Figs. 2, 5b–f and 6, Tables 1–2 and S12–S15 | [Selections and scoring outputs](source_data/cross_encoder/) | [Development and task comparison](../../neuroprivacy/study_v8/comparison.py), [registered settings](protocol.yaml), [core framework](../../neuroprivacy/fed_spbnp/) |
| Pairwise source accuracy and encoder adaptation, Figs. 3 and 5a, Tables S4 and S16 | [Paired comparisons](source_data/cross_encoder/), [adaptation](source_data/encoder_depth.csv), [record roles](source_data/record_concordance.csv), [matched H40](source_data/opt_rank.csv) | [Aggregate plotting](source/render_cross.py) |
| Cohort-specific evaluations including local gating, rolling history, sensor sensitivity, history dose and rank, Figs. S1–S3 and Tables S1–S11 | [Aggregate CSV files](source_data/) | [Supplementary rendering](source/make_figures.py), [Final Protocol 1.0 report](../../results/report.md) |
| Full-head calibration, effective background weight, selective decoding, matched dimensions, history addenda and recentering, Fig. S5 and Tables S20 and S22–S24 | [Revision receipts](source_data/revision/) | [Calibration, history and alignment controls](../../neuroprivacy/study_v8/controls.py) and [aggregate rendering](source/render_revision.py) |
| Curvature audit, 1Q/2Q sketch, secure-aggregation message size and L-BFGS vs. AGD, Fig. S6 and Tables S25–S27 | [Revision receipts](source_data/revision/) | [Sketch and optimizer comparisons](../../neuroprivacy/study_v8/sketch.py) and [aggregate audit rendering](source/render_revision.py) |
| Per-cohort hypothesis summaries, inference index and retrospective Holm analysis, Tables S17–S19 and S21 | [Cross-representation results](source_data/cross_encoder/) and [table fragments](tables/) | [Statistics](../../neuroprivacy/study_v8/statistics.py) and [table renderer](source/render_revision.py) |

## Run the task and engineering analyses with authorized inputs

~~~sh
python -m pip install -r requirements-fed-spbnp.txt -r experiments/manuscript_v8/requirements.txt
~~~

A [feature panel](../../neuroprivacy/study_v8/panels.py) consists of background groups, target histories and target sessions. Each group and history is an `(X, y)` pair of fixed-feature rows and binary labels. Each target session is a `Current` with preassigned disjoint calibration and test blocks, offset features and the offset ridge. Arrange target participants in adjacent reciprocal pairs. Keep the same order across repeated checkpoints and keep development targets separate from evaluation targets. Background task feature rows have norm at most one.

- `development_grid(development_panels)` selects the ridge, structured rank and scalar penalty from six development participants with 12 fixed background participants. The registered candidate ranks require a head dimension of at least 64.
- `evaluate_panel(panel, selection)` fits the seven arms with the registered SecAgg+ schedule. It yields local analysis rows and background engineering measurements. `aggregate([rows, ...])` averages checkpoints within participants and then within pairs for cohort reporting.
- `calibration_controls`, `history_controls` and `scores_with_alignment` accept an existing background package. `compare_sketches` and `compare_optimizers` are exact-arithmetic offline comparisons. `measure_sketch_query` measures the serialized bytes of one full-roster Flower query.
- [EEGPT extraction and development normalization](../../neuroprivacy/study_v8/eegpt.py) accept registered 43-channel trial windows and locally acquired encoder source and converted weights. Install PyTorch and safetensors for encoder inference. The code checks both input SHA-256 digests. The architecture and checkpoint family are documented by the [EEGPT authors](https://github.com/BINE022/EEGPT).

Participant-level reruns use the original controlled workspace's trial assignments, frozen features, encoder weights and fitted artifacts. The public adapters accept feature panels from the caller. Paper receipts retain the original runner hashes. Source-exposure and curvature-audit results are available as grouped statistics and reproduced through the aggregate renderers.
