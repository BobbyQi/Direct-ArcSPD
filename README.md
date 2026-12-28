# Direct-ArcSPD

## Project overview

Code for *Robust Functional Connectome Representation for Individual Prediction under Reduced fMRI Sampling*. The project implements subject-level resting-state fMRI representations for cognitive prediction, behavioral regression and autism classification. The experiments assess predictive performance and stability under changes in observation duration and sampling. Models are fitted separately in each cohort. This repository starts with preprocessed component or regional time series.

## Method overview

Within each retained temporal view, regional signals are standardized and an OAS covariance estimate is converted to a correlation matrix. Centered, unit-normalized Fisher edge profiles define a within-participant agreement reference. The view logits combine twice the agreement cosine and the log square root of the observed fraction of the run. A 50:50 mixture of softmax and uniform weights gives the consensus correlation matrix. Direct-ArcSPD inverts this matrix, normalizes the precision diagonal to one, applies the matrix logarithm and vectorizes the upper triangle with off-diagonal weight √2. A first-order arc-cosine kernel operates on centered unit profiles.

| Public function | Input | Output |
|---|---|---|
| `consensus` | Time × regions or runs × time × regions, dataset, mask label and zero-based participant row | Consensus matrix and valid-view weights |
| `representation` | Same axes, with optional variant | One vector of length d(d+1)/2 for d regions |
| `kernel(X, Y)` | Two participant-by-feature arrays, Y defaults to X | Query-by-reference Gram matrix |
| `fit_krr(K, y, alpha, cov)` | Square training kernel, outcomes, scalar or per-target penalty, optional covariates | Callable accepting query kernel and corresponding covariates |
| `fit_svc(K, y, C)` | Training kernel, binary labels and C | Balanced classifier with decision_function |

## Installation

Use Python 3.10 and run from the repository root. The pinned packages reflect the reference environment. Install the PyTorch build appropriate for your hardware. Optional model dependencies are described below.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
```

## Quick start

```bash
python -m examples.quickstart
python -m unittest discover -s tests -v
python -m experiments.run --help
```

The example exercises both prediction heads on synthetic data. Its output has no interpretation as study performance.

## Data preparation

Obtain authorized local copies of HCP Young Adult S1200 PTN, ABIDE I CC200 time series and LEMON Schaefer-200 time series and their corresponding phenotypes. The repository excludes participant lists and raw image preprocessing. Construct **private** CSV manifests after matching and filtering the records. The row order controls folds and random masks. Avoid sorting independently by outcome. Keep group strings in their original order or recode them with the same lexicographic ordering.

Each row needs `file,length,group`, followed by columns prefixed with `y_` and `cov_` in the orders below. Files are whitespace-delimited text or numeric NPY, resolved relative to the manifest. Each is a finite matrix with 200 columns, one row per frame. Length denotes frames per run. Additional HCP fields are `ptn_row` and `stats32`.

| Folder | Rows and signals | Outcomes in order | Covariates in order | Group |
|---|---|---|---|---|
| hcp | 991 × four runs × 1,200 frames | CogFluidComp_Unadj, CogCrystalComp_Unadj, CogTotalComp_Unadj | Male indicator, indicators for 22–25, 26–30, 31–35 and 36+, Mean_RelativeRMS | Family, 428 groups |
| abide | 736 single runs, 78–296 frames | ASD indicator, DX_GROUP equal to 1 | AGE_AT_SCAN, SEX, func_mean_fd | SITE_ID, 19 sites |
| iq | 593 single runs | FIQ, VIQ, PIQ | Same three ABIDE columns plus all site indicators sorted by site | SITE_ID, 13 sites |
| lemon | 197 single runs of 652 frames | LPS_1, UPPS_lack_perseverance, PSQ_OverallScore | age_midpoint from the cohort master table, male indicator, mean_fd | Constant string |

- HCP uses d200 PTN subject order. Stack REST1_LR, REST1_RL, REST2_LR and REST2_RL vertically. The loader separates runs before windowing. Use complete cases for the three cognitive scores, sex, age group, motion and family. Set ptn_row to the zero-based official netmats1 row. To reproduce the two precision paths in the study cache, set stats32 to 1 for rows with both SCPT_TPRT and PercStress_Unadj available, otherwise 0. This flag controls rounding of within-run means and standard deviations before float16 storage. It is never a predictor. There are 983 ones and eight zeros.
- ABIDE applies the following filters independently to classification and IQ. Match CC200 files to phenotypes, retain ages 5–90, valid SEX and DX_GROUP codes 1 or 2, mean FD ≤0.20 and func_perc_fd ≤20. Exclude any fail in qc_rater_1, qc_func_rater_2 or qc_func_rater_3. Require at least 64 frames and regional SD ≥1e−8. IQ additionally requires all three scores in [40,160]. Keep sites with at least five remaining participants and sort by site then numeric participant ID.
- LEMON follows the order of the local QC master table after joining behavioral data. Require complete outcomes and covariates and valid regional data. Preserve the original 652 frames without resampling. Exact split replication requires the original row order.
- For network analysis also provide `data/hcp/melodic_IC_sum.nii.gz` from the group d200 ICA report, the aligned 2 mm Schaefer-200 seven-network atlas as `atlas.nii.gz`, and its label order as `order.txt` with parcel number and network-bearing parcel name in the first two columns. The program checks the grid and component counts.

```bash
python -m experiments.prepare hcp private/hcp.csv --netmats private/netmats1.txt
python -m experiments.prepare abide private/abide.csv
python -m experiments.prepare iq private/iq.csv
python -m experiments.prepare lemon private/lemon.csv
```

Preparation requires a new dataset folder. It creates `data/<folder>/runs.npy` with axes participant, run, time and region, padded only beyond each valid length. `cohort.npz` holds y, cov, groups, lengths and stats32. HCP edges.npy stores 19,900 strict upper-triangle entries. Keep all input files, derived arrays, predictions, cache signatures and output folders private.

## Reproducing the experiments

Commands use the prepared data above. The runner accepts `--data` and `--out` to override the default data and outputs directories. Use a fresh output root after changing code or data. Run one command at a time when sharing a cache. The comparison command reads the four-method predictions produced by the four command.

| Manuscript | Command | Main output under outputs |
|---|---|---|
| Table 2 | `python -m experiments.run main` | hcp/main.csv, main_paired.csv |
| Family-block test | `python -m experiments.run permutation` | hcp/permutation.csv |
| Figure 2 | `python -m experiments.run duration` | hcp/duration.csv, duration_paired.csv |
| Figure 3 | `python -m experiments.run increment` | hcp/increment.csv, increment_ci.csv |
| Figure 4 | `python -m experiments.run four` | hcp/four.csv, four_drops.csv, four_paired.csv |
| Figures 5 and 6 | `python -m experiments.run identification` | hcp/identification.csv, run_pairs.csv, topk.csv |
| Table 3 and Figure 7 | `python -m experiments.run ablation` | hcp/ablation.csv, ablation_drops.csv, ablation_paired.csv |
| Table 4 | `python -m experiments.run comparison --moment private/MOMENT-1-base` | hcp/comparison.csv |
| Tables 5 and 6, leave-one-site-out | `python -m experiments.run external` | abide/external.csv, abide/loso.csv, lemon/external.csv, paired_statistics.csv |
| ABIDE IQ | `python -m experiments.run iq` | iq/iq.csv |
| Figure 8 | `python -m experiments.run network` | hcp/threshold_mapping.csv, network_stability.csv, network_ablation.csv, matched_random.csv, stability_prediction_association.csv |

These commands generate numerical results. Out-of-fold arrays use repeat, observation, participant and outcome axes. Target indices follow the row order in the data specification. Evaluate each mask and repetition separately before averaging. Full HCP extraction, nested tangent projections, neural training and network refits require substantial time and memory. A single 991 × 20,100 float32 feature array occupies about 76 MiB. Network analysis caches hundreds of matched deletions.

### Figures

Run the corresponding experiment first. The plotting script reads local outputs and writes PDFs and PNGs under `outputs/figures`. Pass the manuscript figure number, for example

```bash
python analysis/figures.py 4
```

| Figure | Required command in the table above |
|---|---|
| 2 | duration |
| 3 | increment |
| 4 | four |
| 5 and 6 | identification |
| 7 | ablation |
| 8 | network |

Figures 4 and 6 use adapted study plotting routines. The other quantitative layouts follow the manuscript captions and may differ visually from the manuscript artwork. Figure 1 is a conceptual illustration. The manuscript and artwork are excluded.

## Experimental configurations

- HCP uses family-grouped five-fold evaluation for repeats 301–320 in the main analysis and 301–305 in the supplementary prediction analyses. Four inner folds minimize validation MAE separately by target over 13 log-spaced KRR penalties from 0.001 to 1,000. The permutation test uses repeat 301 and 500 equal-size family-block residual shuffles. The main covariate baseline uses ridge. Incremental prediction uses the training-fold OLS covariate component. FC-only includes an intercept.
- Short-run simulations rebuild windows inside each retained segment using proportionally rounded starts and lengths. The mask experiments intersect each original window with one common set of retained frames per run. Views with fewer than two frames are omitted. HCP uses three 300-point locations, ten random deletions, three block positions and stride four with offset zero, plus the full reference. External experiments omit the 300-point condition and use all four stride offsets. The model is fitted on full training scans only. Original preprocessing and motion summaries remain fixed.
- The 256 and 1,200 single-scale variants build their own reference centers. The other ablations vary weights, geometry or readout individually. RBF gamma ranges from 2⁻⁶ through 2⁴ in powers of two and is selected jointly with regularization. The tangent reference is computed within training partitions. Figure 5A compares four-run consensus profiles at each duration with the full four-run reference using 20,000 sampled participant pairs. Figure 5B uses full 20,100-dimensional single-run profiles. Figure 6 averages OAS correlations within each session before comparing sessions.
- ABIDE classification uses site and diagnosis strata where feasible, with site fallback. The FC classifier uses a balanced precomputed-kernel SVC. The covariate baseline is separate logistic regression. Select C by four-fold inner AUC over 0.01, 0.1, 1, 10 and 100. IQ uses site strata. LEMON uses shuffled participant folds. Each external cohort has five repeats of five folds. The networks and the phenotypic outcomes are evaluated independently within each dataset.
- For HCP robustness, each paired draw selects a repetition and resamples families together. Percentile intervals use 2,000 draws. Absolute differences and drop reductions enter a joint BH correction of 30 tests for Figure 4 and 90 for ablations. External inference jointly corrects 33 tests with paired participant resampling, stratified by site and diagnosis for ASD. The main analysis uses 5,000 draws. Network analyses separate the original 224 effects and 112 duration contrasts from threshold sensitivity tests. Focused mean and task-specific families have 18 and 54 tests, with 9 and 27 additional comparisons. The two focal network pairs use 100 size- and diagonal-matched draws each, including possible overlap and Other features. Four one-sided empirical tests use add-one correction. Exploratory associations use 720 network permutations and 34 tests. Feature removal concerns log-domain coordinates.
- Numerical differences can arise from BLAS, eigensolvers, GPU kernels, model releases and participant order. Full retraining of every benchmark has not been validated in this distribution. The nine-method comparison reports descriptive metrics. Do not transfer adjusted significance values from a comparison with a different set of models.

## Optional baselines

Obtain these repositories independently and follow their environment instructions. Place their trusted checkout roots on PYTHONPATH for the commands that use them. The study environment included omegaconf 2.3.0, einops 0.8.1 and torch-geometric 2.7.0. The PyTorch adapters import external architectures only on demand.

| Reference | Revision or implementation | License information |
|---|---|---|
| [Brain Network Transformer, Kan et al.](https://github.com/Wayfear/BrainNetworkTransformer) | 8a588aadad0166209269fa114e5df4e42209e207 | MIT |
| [BolT, Bedel et al.](https://github.com/icon-lab/BolT) | f7c713f9eaf4c37855e84ba125ea2d2f14474fac | GPL v3, review obligations before distributing a combined work |
| [VarCoNet, variability-aware self-supervised connectome extraction](https://github.com/CharLamp10/VarCoNet-V2) | 545a4624468e97b3771fc27c729cdc93761845d4 | MIT |
| [MOMENT, Goswami et al.](https://github.com/moment-timeseries-foundation-model/moment) | momentfm 0.1.5 with a local [MOMENT-1-base](https://huggingface.co/AutonLab/MOMENT-1-base) snapshot | MIT, record the exact weight revision separately |
| [BrainNetCNN, Kawahara et al.](https://github.com/jeremykawahara/ann4brains) | Local multitask PyTorch implementation | Original Caffe implementation under CC BY-NC-SA 4.0 is excluded |

```bash
export PYTHONPATH="$PWD/../vendor/VarCoNet-V2:$PWD/../vendor/BrainNetworkTransformer:$PWD/../vendor/BolT"
```

Use the VarCoNet checkout for Figure 4. Validation selects the encoder epoch using centered views. Downstream embeddings pool all chronological segments within the observed frames of each run. Table 4 also requires BNT, BolT and the frozen MOMENT checkpoint. Keep repositories and model files outside version control. No third-party model source or weights are bundled.

## Repository structure

- `direct_arcspd/` contains sampling, connectivity geometry, kernels, nested selection and prediction.
- `experiments/` contains data preparation, experiment dispatch, identification, network analysis and inference.
- `baselines/` contains ridge and neural adapters.
- `analysis/` renders figures from saved results.
- `examples/` and `tests/` use synthetic data.

## Citation

*Robust Functional Connectome Representation for Individual Prediction under Reduced fMRI Sampling*. Cite the [project repository](https://github.com/BobbyQi/Direct-ArcSPD) and record the commit used. No publication identifier has been assigned here.

## Acknowledgments

We thank the HCP, ABIDE and LEMON consortia and the developers of the comparison methods. Follow each data provider's access, citation and acknowledgment requirements. No project-wide license has been selected.
