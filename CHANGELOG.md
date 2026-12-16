# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [10.5.0] - 2026-12-16

### Added

- Add `get_attention_readout` to `TabPFNClassifier` and `TabPFNRegressor` (TabPFN v3 and v3.5). It returns the attention that test rows put on train rows, from the classifier's attention decoder (`layer="decoder"`) or from the last ICL layer (`layer="last_icl"`, also for regression). A regressor fitted on several targets returns one readout per target. ([#1482](https://github.com/PriorLabs/TabPFN/pull/1482))

### Fixed

- `import tabpfn` works with scikit-learn 1.10, and on it the CPU quantile preprocessing gives the same features as on earlier versions. ([#1487](https://github.com/PriorLabs/TabPFN/pull/1487))
- Fix `inference_precision=torch.bfloat16`, which raised `TypeError: Got unsupported ScalarType BFloat16` in fit or predict. The GPU preprocessing now reads the rows in float32 and casts them to bfloat16 only for the model. ([#1490](https://github.com/PriorLabs/TabPFN/pull/1490))


## [10.4.0] - 2026-12-14

### Added

- Add a FlashAttention-4 attention backend for Hopper and Blackwell GPUs, installed with `pip install "tabpfn[fa4]"` (or `[fa4-cu13]` on CUDA 13) and used automatically for fp16 attention. bf16 stays on SDPA on Blackwell, with a one-time warning. The FA3 backend is unchanged and, when installed, still takes the Hopper calls it took before; FA4 serves the rest. ([#1291](https://github.com/PriorLabs/TabPFN/pull/1291))
- Add multi-target regression to `TabPFNRegressor`: `fit` accepts `y` of shape `(n_samples, n_targets)`, and `predict` returns one column per target. With an integer `random_state`, each target is predicted exactly as a separate single-target fit would predict it, and all targets share one copy of the model weights. The per-target regressors are available as `target_estimators_`. ([#1449](https://github.com/PriorLabs/TabPFN/pull/1449))
- Add multi-target finetuning to `FinetunedTabPFNRegressor`: `fit` accepts `y` of shape `(n_samples, n_targets)` and finetunes one shared model on all targets, and `predict` returns one column per target. Validation weighs every target equally, whatever its scale. ([#1450](https://github.com/PriorLabs/TabPFN/pull/1450))
- Add an experimental `additional_model_input` argument to `fit`. It is passed unchanged to the model, for architectures that support it. ([#1472](https://github.com/PriorLabs/TabPFN/pull/1472))

### Changed

- A `kv_cache_precision` that the model does not support now raises a `ValueError`, instead of warning and keeping the cache unquantized. `"adaptive"` on such a model uses the model's default. ([#1469](https://github.com/PriorLabs/TabPFN/pull/1469))


## [10.3.0] - 2026-11-26

### Added

- Add `SKILL.md`, a usage guide for coding agents that use TabPFN. ([#1443](https://github.com/PriorLabs/TabPFN/pull/1443))
- Add the `TABPFN_HOST_MODEL_INPUT_MIN_BYTES` setting: the input size from which a model that reads its input from host memory gets it there instead of on the inference device (default 16 GiB). ([#1451](https://github.com/PriorLabs/TabPFN/pull/1451))
- Add a `kv_cache_on_host` option to `TabPFNClassifier`/`TabPFNRegressor` for `fit_mode="fit_with_cache"`: whether the KV cache keeps its keys and values in host memory. `None` (default) lets the model architecture decide. ([#1457](https://github.com/PriorLabs/TabPFN/pull/1457))

### Changed

- `fit_mode="fit_with_cache"` writes an ensemble member that shares the caller's table to the device a block of rows at a time, rather than building the member's whole table on the host first. ([#1445](https://github.com/PriorLabs/TabPFN/pull/1445))
- The fingerprint feature copies and rounds a block of rows at a time on the host, rather than the whole table, so GPU preprocessing no longer holds two host copies of each ensemble member's training table. ([#1446](https://github.com/PriorLabs/TabPFN/pull/1446))
- At predict, a float32 test table with categorical columns is cleaned into a float32 table, so ensemble members whose CPU preprocessing only selects, reorders or encodes (as with GPU preprocessing) read it and hold only the columns they encode, also when they subsample features, rather than a float64 copy each. Members that cannot share it encode their own copy in place. ([#1448](https://github.com/PriorLabs/TabPFN/pull/1448))
- `fit_with_cache` uses less peak GPU and host memory on large tables. ([#1451](https://github.com/PriorLabs/TabPFN/pull/1451))
- The `fit_with_cache` build tells a model whose `forward` takes `free_x_host` that it may free a host-memory input once it has read it. ([#1452](https://github.com/PriorLabs/TabPFN/pull/1452))
- Date and text expansion does not copy the input frame. The columns that it keeps share the input's memory. ([#1459](https://github.com/PriorLabs/TabPFN/pull/1459))
- `fit` validates and cleans the input one range of columns at a time when reading it whole would convert all of it. The cleaned table is float32 when every ensemble member reads float32, as with GPU preprocessing. This reduces host memory for tables with integer, boolean, nullable, categorical, string, date or float64 columns. Predictions are the same as with a float64 table: the constant columns and the feature-importance order are decided on the input before the cast to float32. If float32 cannot hold the category or group codes exactly, the table stays float64. ([#1460](https://github.com/PriorLabs/TabPFN/pull/1460))
- Inside `overwrite_fit_input()`, `fit` frees the memory of its input while it cleans it. It empties a frame after the targets are validated and frees the frame's blocks during cleaning. For a float32 table, it casts a wider numeric array to float32 in the array's own memory. A fit never writes into the memory of a read-only array or of an array that another fitted model reads. A fit refuses an input whose memory an earlier fit overwrote. ([#1462](https://github.com/PriorLabs/TabPFN/pull/1462))
- Ensemble preprocessing copies the columns each member reads faster, which speeds up fit and predict on wide tables, in particular those with date or text columns. ([#1463](https://github.com/PriorLabs/TabPFN/pull/1463))
- With `fit_mode="fit_with_cache"` and GPU preprocessing, preparing the training data needs less GPU memory, so larger tables fit without CUDA out-of-memory errors. ([#1465](https://github.com/PriorLabs/TabPFN/pull/1465))
- The GPU-preprocessed model input of an ensemble member can be produced one block of cells at a time, without building the whole input. ([#1467](https://github.com/PriorLabs/TabPFN/pull/1467))
- When an ensemble member's model input is held in host memory, a model that reads row sources gets the input as blocks computed on demand. The whole input is not built. ([#1468](https://github.com/PriorLabs/TabPFN/pull/1468))

### Fixed

- The `safepower` preprocessing no longer turns numeric columns that lie far from zero relative to their spread, such as years or coordinates, into a constant, and its CPU and GPU implementations now agree on such columns. Models whose configuration applies `safepower` to features (among the bundled ones the v2 regressor) can give different predictions on tables with such a column; other columns are unchanged up to rounding. No configuration change is needed. ([#1464](https://github.com/PriorLabs/TabPFN/pull/1464))
- With GPU preprocessing, the `safepower` feature transform gives the same results on tables large enough to be processed in parts as it does on smaller ones. ([#1465](https://github.com/PriorLabs/TabPFN/pull/1465))
- The `"zero_inflated"` preset of `TabPFNRegressor` now sets `REGRESSION_TARGET_SIGN_FLIP=False` and `AVERAGE_BEFORE_SOFTMAX=False`. A key in `inference_config` or an `average_before_softmax` argument still wins. ([#1470](https://github.com/PriorLabs/TabPFN/pull/1470))


## [10.2.0] - 2026-11-17

### Added

- Add `TabPFNRegressor(presets=...)`, named bundles of `inference_config` values. The `"zero_inflated"` preset is for nonnegative targets with many exact zeros: it sets the `log_fixed_atom` target transform and the `nonnegative_and_capped` readout. On the models up to TabPFN-3.5 it sets `log_quantile_gap` with the same readout instead. `fit` suggests the preset, once per process, for nonnegative targets with more than 20% zeros and at least 50 widely spread, non-count positives. ([#1413](https://github.com/PriorLabs/TabPFN/pull/1413))
- With GPU preprocessing, a table held in host memory goes through the selective steps (quantile, squashing, safepower, robust) a block at a time, and the fingerprint hashes it where it is. Any other step that cannot run by blocks raises on such a table. ([#1426](https://github.com/PriorLabs/TabPFN/pull/1426))
- Add the `"grouped"` preset for `group_col` data, on both estimators: `presets="grouped"` sets `APPEND_GROUP_AGGREGATES=True` and `POOL_GROUP_PREDICTIONS="mean"`. `TabPFNClassifier` gets the `presets` argument for it. Both modes are computed over the rows passed to predict, so predict all rows of a group in one call. ([#1434](https://github.com/PriorLabs/TabPFN/pull/1434))

### Changed

- A CPU preprocessing pipeline that writes nothing into a float32 input no longer copies it at predict, nor at fit inside `overwrite_fit_input()`. ([#1425](https://github.com/PriorLabs/TabPFN/pull/1425))
- With GPU preprocessing, random sign flips and the feature shuffle write into a table they may consume, and run on a table held in host memory without moving it to the GPU. ([#1438](https://github.com/PriorLabs/TabPFN/pull/1438))
- With GPU preprocessing, the quantile, squashing and safepower steps transform a table they may consume in place, a block of columns at a time. Quantile and safepower can then differ from a fit over all columns by float rounding. ([#1440](https://github.com/PriorLabs/TabPFN/pull/1440))
- When every CPU preprocessing step only selects, reorders or encodes (as with GPU preprocessing), ensemble members fitted inside `overwrite_fit_input()` read the caller's table and hold only the categorical columns they encode, rather than a copy each. At predict, a test table without categorical columns is read the same way. ([#1442](https://github.com/PriorLabs/TabPFN/pull/1442))


## [10.1.0] - 2026-11-17

### Breaking Changes

- `fit` now accepts `sample_weight`, so scikit-learn meta-estimators pass weights to it, and `fit` raises for models without `SAMPLE_WEIGHT_MODE`. `BaggingClassifier(TabPFNClassifier())` and `BaggingRegressor(TabPFNRegressor())` raise in `fit` with any `bootstrap` and `max_samples`, because they pass their row counts as weights instead of fitting on a row subset. `CalibratedClassifierCV(TabPFNClassifier()).fit(X, y, sample_weight=w)` raises instead of warning that the estimator ignores the weights. No released model supports sample weights yet. ([#1415](https://github.com/PriorLabs/TabPFN/pull/1415))
- A missing value in a `group_col` column now raises in `fit` and `predict`. Before, such a row was treated as belonging to no known group. ([#1418](https://github.com/PriorLabs/TabPFN/pull/1418))

### Added

- Add the `log_quantile_gap`, `log_fixed_atom` and `log1p_target` regression target transforms for nonnegative targets. `log_quantile_gap` and `log_fixed_atom` decode a range to exactly 0 for zero-inflated targets. `log1p_target` encodes log1p(y) of the raw target and decodes negative codes to 0. ([#1409](https://github.com/PriorLabs/TabPFN/pull/1409))
- Add `InferenceConfig.REGRESSION_READOUT`. With `"nonnegative_and_capped"`, the regression outputs of a nonnegative target are read from the ensemble's averaged distribution of max(Y, 0) given Y <= y_max, with y_max the largest training target. ([#1410](https://github.com/PriorLabs/TabPFN/pull/1410))
- Add `RegressorTuningConfig.calibrate_mean`. It multiplies the predicted mean by a constant fitted on the tuning holdout rows. Its only `mean_calibration_mode`, `"tweedie"`, picks the constant that minimizes the Tweedie deviance (power `mean_calibration_power`, default 1.5). ([#1411](https://github.com/PriorLabs/TabPFN/pull/1411))
- `RegressorTuningConfig.calibrate_mean` weights each tuning holdout row by `sample_weight * label_reliability`. For an exposure, pass the rate as the target and the exposure as `sample_weight`. ([#1412](https://github.com/PriorLabs/TabPFN/pull/1412))
- `TabPFNClassifier.fit` and `TabPFNRegressor.fit` take experimental `sample_weight` and `label_reliability` arguments, applied by models whose inference config sets `SAMPLE_WEIGHT_MODE`. For every other model `fit` raises when they are given. ([#1415](https://github.com/PriorLabs/TabPFN/pull/1415))
- Two `inference_config` flags add transductive modes for `group_col` data: `APPEND_GROUP_AGGREGATES` appends per-group aggregates of the features, and `POOL_GROUP_PREDICTIONS` gives the rows of a group their mean or geometric-mean prediction when every group has one label. A missing value in a `group_col` column is now refused. ([#1418](https://github.com/PriorLabs/TabPFN/pull/1418))
- `sample_weight` and `label_reliability` can be combined with `tuning_config`: each tuning fold is fit with the weights of its rows, and a holdout row counts in the tuned metric in proportion to `sample_weight * label_reliability`. ([#1428](https://github.com/PriorLabs/TabPFN/pull/1428))
- Add `InferenceConfig.AVERAGE_BEFORE_SOFTMAX`, so a checkpoint can set whether the ensemble averages logits or probabilities. `average_before_softmax` now defaults to `"auto"`, which uses the checkpoint's value. ([#1432](https://github.com/PriorLabs/TabPFN/pull/1432))

### Changed

- Lower peak host and GPU memory when fitting and predicting on large tables: preprocessing works in place by blocks, a float32 input stays float32 where the values are not changed, and the model input can stay in host memory for a model whose `forward` takes `x_host`. Add `tabpfn.preprocessing.clean.overwrite_fit_input()` to let `fit` write into an array the caller will not read again. ([#1422](https://github.com/PriorLabs/TabPFN/pull/1422))
- With `ENABLE_GPU_PREPROCESSING`, the `robust` preset runs on the GPU in float32. ([#1424](https://github.com/PriorLabs/TabPFN/pull/1424))
- With `APPEND_GROUP_AGGREGATES`, the fit selects the per-group aggregates faster: on `n_preprocessing_jobs` threads, and for numeric columns on the GPU when `ENABLE_GPU_PREPROCESSING` is set and the estimator runs on a CUDA device. The default of one job on CPU is unchanged. ([#1429](https://github.com/PriorLabs/TabPFN/pull/1429))

### Fixed

- `TabPFNRegressor.predict` with `fit_mode="fit_with_cache"` now predicts large test sets in blocks of rows, so peak memory no longer grows with the number of test rows. The block size is set by `TABPFN_MAX_REGRESSOR_PREDICT_ROWS` (default 65,536; 0 disables it). ([#1417](https://github.com/PriorLabs/TabPFN/pull/1417))


## [10.0.0] - 2026-11-13

### Breaking Changes

- Previously saved fitted regressors (`.tabpfn_fit` archives and pickled estimators) are incompatible with the updated target preprocessing and must be refitted. Custom fine-tuning loops must pass `y_train_mean` and `y_train_std` to `fit_from_preprocessed`. ([#1198](https://github.com/PriorLabs/TabPFN/pull/1198))

### Added

- Add optional numerical sign flipping with `PreprocessorConfig(random_sign_flip_numericals=True)`, using reproducible signs per ensemble member after preprocessing. ([#1381](https://github.com/PriorLabs/TabPFN/pull/1381))
- `TabPFNClassifier` and `TabPFNRegressor` take `group_col`: the label of the column that says which group a row belongs to, or a list of labels whose joint value is one composite key. The selected columns are replaced by one categorical feature holding that key's integer code, fitted on the training rows alone. ([#1392](https://github.com/PriorLabs/TabPFN/pull/1392))
- Add `REGRESSION_TARGET_SIGN_FLIP` to `InferenceConfig`: when enabled, about half the regression ensemble members see their standardized target negated, and their predictions are mirrored back. ([#1393](https://github.com/PriorLabs/TabPFN/pull/1393))
- The `quantile_norm`, `quantile_norm_coarse` and `quantile_norm_fine` presets now run on GPU when GPU preprocessing is enabled. ([#1397](https://github.com/PriorLabs/TabPFN/pull/1397))
- The `safepower` preset now runs on GPU when GPU preprocessing is enabled. ([#1398](https://github.com/PriorLabs/TabPFN/pull/1398))

### Changed

- Regression ensembles now normalize targets using each member’s training rows; without subsampling, only floating-point differences are expected. ([#1198](https://github.com/PriorLabs/TabPFN/pull/1198))
- Regression target transforms now act on raw targets before final standardization. Both `power` and `safepower` retain input standardization; `None` and `"none"` retain standardization only. Invalid `log` and `1_plus_log` target domains now raise clear errors during fitting, and `exp` warns when transformed targets would overflow in float32. ([#1199](https://github.com/PriorLabs/TabPFN/pull/1199))
- Predicting on several devices uses less peak host memory. Predictions are unchanged. ([#1327](https://github.com/PriorLabs/TabPFN/pull/1327))
- The license acceptance prompts, license errors and README now state that your datasets stay local and are never sent to Prior Labs. ([#1339](https://github.com/PriorLabs/TabPFN/pull/1339))
- Correct stale README claims: the offline-usage FAQ keeps the downloaded checkpoint filename, the Linux cache path notes `XDG_CACHE_HOME`, the prediction tip points at `fit_mode="fit_with_cache"` instead of manual test-set chunking, `TABPFN_MODEL_VERSION` is documented, and TabPFN-3.5-Fast is named in the license section and the license-acceptance FAQ. ([#1361](https://github.com/PriorLabs/TabPFN/pull/1361))
- The `inference_precision` docstrings of `TabPFNClassifier` and `TabPFNRegressor` now state that predicting a row alone or in a batch gives exactly the same result only with `torch.float64`. ([#1389](https://github.com/PriorLabs/TabPFN/pull/1389))
- TabPFN-3.5 uses native grouped-query attention on CPU (PyTorch 2.9+) instead of copying the shared K/V head, so predictions are faster, mainly with `fit_mode="fit_with_cache"`. ([#1395](https://github.com/PriorLabs/TabPFN/pull/1395))
- Attention no longer copies its inputs on CUDA and CPU. This lowers GPU memory and speeds up predictions, most for classification on large training sets. Outputs are unchanged. ([#1396](https://github.com/PriorLabs/TabPFN/pull/1396))
- Attention over an int8 or float8 KV cache now casts the cache and folds the scales into the query and the output, which makes cached predicts on large training sets faster. Custom attention backends now receive the cast cache instead of the dequantized one (see `AttentionBackend`). ([#1402](https://github.com/PriorLabs/TabPFN/pull/1402))
- The many-class decoder now runs one attention call per 64 classes and no longer copies the one-hot targets over the heads. Its peak memory no longer grows with the class count, and cached predicts are faster. ([#1403](https://github.com/PriorLabs/TabPFN/pull/1403))
- The GPU quantile transform step now transforms its target columns in place, one row chunk at a time, through a new `out=` argument on `TorchQuantileTransformer.transform`. This lowers its peak GPU memory on inputs that need several chunks by up to one copy of the transformed columns. ([#1405](https://github.com/PriorLabs/TabPFN/pull/1405))

### Fixed

- When an API key is valid but the model license has not been accepted, TabPFN now opens the license acceptance page directly, or links to it when no browser is available. ([#1340](https://github.com/PriorLabs/TabPFN/pull/1340))
- Fix silently wrong predictions on MPS with 65,536 or more training rows (torch <= 2.14). ([#1358](https://github.com/PriorLabs/TabPFN/pull/1358))
- Accept any real number in [0, 1] as a quantile in `TabPFNRegressor.predict` and `predict_batched`, including `np.float32` values and the ints 0 and 1, and report out-of-range quantiles as a range error. ([#1375](https://github.com/PriorLabs/TabPFN/pull/1375))
- Remove constant features before adding polynomial features, so constant columns no longer change predictions when `POLYNOMIAL_FEATURES` is set. ([#1376](https://github.com/PriorLabs/TabPFN/pull/1376))
- Development and release tooling no longer trusts the compromised eMudhra (emSign) CAs: pinned certifi, uv, pip and pypa/gh-action-pypi-publish are bumped to their fixed releases. ([#1377](https://github.com/PriorLabs/TabPFN/pull/1377))
- Saving a fitted model whose `model_path` is a `pathlib.Path` (or a list of them) no longer fails with "Object of type PosixPath is not JSON serializable". ([#1387](https://github.com/PriorLabs/TabPFN/pull/1387))
- `TabPFNRegressor` with `inference_precision=torch.float64` now keeps float64 precision in its predictions. ([#1388](https://github.com/PriorLabs/TabPFN/pull/1388))
- Fix regression predictions for target transforms that reverse the order of the target, including when their outer borders are cancelled. ([#1393](https://github.com/PriorLabs/TabPFN/pull/1393))
- The `safepower` preset now leaves a column unchanged before scaling when its non-missing values are equal up to rounding. Before, such columns with missing values could map test values to huge numbers or infinity. ([#1398](https://github.com/PriorLabs/TabPFN/pull/1398))
- Fix excessive memory use on CPUs with AVX512-BF16 (AMD Zen 4 and later, Intel Sapphire Rapids and later), due to batching of estimators. ([#1400](https://github.com/PriorLabs/TabPFN/pull/1400))


## [9.2.0] - 2026-10-12

### Added

- Add an opt-in `enable_torch_compile` setting to classifiers and regressors, with selective compilation of v3.5 aggregation regions on PyTorch 2.6 or newer. ([#1331](https://github.com/PriorLabs/TabPFN/pull/1331))

### Fixed

- Fix incorrect predictions and repeated cache dequantization for batched TabPFN-3 and TabPFN-3.5 cached inference with memory saving enabled. ([#1365](https://github.com/PriorLabs/TabPFN/pull/1365))


## [9.1.0] - 2026-10-02

### Breaking Changes

- Remove the unused `cache_trainset_representation` argument from `ArchitectureModule.get_architecture`, `load_model` and `load_model_criterion_config`, and the `fit_mode` argument from `initialize_tabpfn_model`. ([#1250](https://github.com/PriorLabs/TabPFN/pull/1250))
- Replace `ClassifierModelSpecs`, `RegressorModelSpecs`, and `BaseModelSpecs` with the unified `ModelSpecs` dataclass. Update imports, constructors, and task-specific type checks; retain `norm_criterion` for legacy regression models without embedded borders. ([#1315](https://github.com/PriorLabs/TabPFN/pull/1315))

### Added

- Add `kv_cache_precision="adaptive"`. ([#1299](https://github.com/PriorLabs/TabPFN/pull/1299))
- Add a shared `ModelSpecs` dataclass for in-memory classification and regression. Regression automatically derives its distribution from `model.regression_borders`; legacy models without embedded borders still require `norm_criterion`. ([#1315](https://github.com/PriorLabs/TabPFN/pull/1315))

### Changed

- Faster modality detection on wide inputs: a numeric array's distinct values are counted for all columns at once instead of per column, a numeric column stored as `object` is recognized with `pd.api.types.infer_dtype` instead of a value-by-value walk, and the nullable-dtype coercion is decided once per dtype. The inferred modalities are unchanged. ([#1255](https://github.com/PriorLabs/TabPFN/pull/1255))
- Building a model from a checkpoint no longer runs torch's random parameter initialisation, which made up most of the per-fit model construction time. ([#1257](https://github.com/PriorLabs/TabPFN/pull/1257))
- `SAMPLE_SUBSAMPLING_METHOD="majority_downsample"` now corrects the target prior shift it introduces, so predicted probabilities and regression distributions are calibrated to the training data rather than to the downsampled context. `predict_proba_batched` and `predict_batched` raise with this sampler; score datasets individually instead. ([#1270](https://github.com/PriorLabs/TabPFN/pull/1270))
- Relabel the README architecture and attention diagrams as TabPFN-3.5. ([#1282](https://github.com/PriorLabs/TabPFN/pull/1282))
- - `examples/finetune_regressor.py` now fine-tunes on the bigger OpenML diamonds dataset. ([#1290](https://github.com/PriorLabs/TabPFN/pull/1290))
- `n_preprocessing_jobs > 1` now parallelises the per-estimator preprocessing over threads instead of processes, which we have found to be faster. Parallelisation is turned off by default, as previously. ([#1295](https://github.com/PriorLabs/TabPFN/pull/1295))
- Link the TabPFN-3.5 technical report and add its BibTeX entry to the README citation section. ([#1296](https://github.com/PriorLabs/TabPFN/pull/1296))
- - Batch estimators. ([#1312](https://github.com/PriorLabs/TabPFN/pull/1312))
- Estimators fitted with `fit_mode="fit_with_cache"` use less host memory and save to smaller files. Predictions are unchanged. ([#1323](https://github.com/PriorLabs/TabPFN/pull/1323))
- Note TabPFN-3.5-Fast alongside TabPFN-3 and TabPFN-3.5 in the README CPU sample-limit description. ([#1328](https://github.com/PriorLabs/TabPFN/pull/1328))

### Fixed

- Fix `FullSupportBarDistribution` CDF, quantiles, and sampling to match its half-normal tails while preserving batch shape, device, and dtype. ([#1215](https://github.com/PriorLabs/TabPFN/pull/1215))
- The opt-in built-model cache (`TABPFN_MODEL_CACHE_SIZE`) now keys on device and inference precision, so estimators with different settings no longer share one model. ([#1219](https://github.com/PriorLabs/TabPFN/pull/1219))
- numpy `StringDType` arrays are accepted as input at fit and predict, like unicode and `object` arrays (numpy 2.5 or newer). ([#1269](https://github.com/PriorLabs/TabPFN/pull/1269))
- Regression density and likelihood evaluation reports far fewer infinite NLLs for targets in a narrow bucket or in a distribution's tail. ([#1288](https://github.com/PriorLabs/TabPFN/pull/1288))
- Fixed `FinetunedTabPFNRegressor` computing the loss against z-scored targets for ensemble members that use a target transform (such as the default `safepower`); their loss now uses the transformed targets they predict in. ([#1290](https://github.com/PriorLabs/TabPFN/pull/1290))
- MPS support and GQA attention now detect the installed torch version correctly when `torch.__version__` is a plain string. ([#1301](https://github.com/PriorLabs/TabPFN/pull/1301))
- Raise a proper validation error when the training inputs have mismatched lengths or are not two-dimensional, so these mistakes are reported as user errors like all other input problems ([#1307](https://github.com/PriorLabs/TabPFN/pull/1307))
- Fixed TabPFN-3.5 jumping too far when it predicts past the range of a feature, most visibly on a time feature whose values repeat, such as a year column with one row per month. Predictions change for any table with values outside the range seen at fit. ([#1310](https://github.com/PriorLabs/TabPFN/pull/1310))
- `TabPFNRegressor` no longer fails or returns meaningless predictions when the target's mean is large relative to its spread (e.g. ID-like values around `1e10`). ([#1311](https://github.com/PriorLabs/TabPFN/pull/1311))
- Allow fitted estimator archives to save supported dataclass-valued initialization parameters such as InferenceConfig. ([#1321](https://github.com/PriorLabs/TabPFN/pull/1321))
- Forced float16 squashing preprocessing no longer squashes a finite extreme value to zero. ([#1322](https://github.com/PriorLabs/TabPFN/pull/1322))
- Saving a fitted estimator no longer copies the model weights, so it uses less memory, and saving a `fit_mode="fit_with_cache"` estimator no longer briefly removes its caches while another thread may be predicting. ([#1325](https://github.com/PriorLabs/TabPFN/pull/1325))
- Fixed `predict` raising `could not convert string to float` when a column was constant or all-missing at fit and held a string at predict. Such a column now gets its fit-time value back at predict, so it carries no information there. ([#1329](https://github.com/PriorLabs/TabPFN/pull/1329))
- Avoid a runtime C compiler requirement in batched v3 and v3.5 regression target encoding on recent PyTorch versions. ([#1338](https://github.com/PriorLabs/TabPFN/pull/1338))


## [9.0.0] - 2026-09-15

### Breaking Changes

- `eval_metric="roc_auc"` combined with `tune_decision_thresholds=True` now raises instead of silently optimizing balanced accuracy. The threshold search scores thresholded labels, and the ROC AUC of a single operating point equals `(TPR + TNR) / 2`, so the two metrics produced identical thresholds. Pass `eval_metric="balanced_accuracy"` to keep the previous behaviour. ([#1153](https://github.com/PriorLabs/TabPFN/pull/1153))
- `eval_metric="log_loss"` combined with `tune_decision_thresholds=True` now raises instead of silently optimizing accuracy. The threshold search scores hard labels, and log loss over clipped hard labels is a constant multiple of the error rate. Use `calibrate_temperature=True`, which optimizes log loss directly. ([#1239](https://github.com/PriorLabs/TabPFN/pull/1239))
- TabPFN-3.5 is the default model: `TabPFNClassifier()` and `TabPFNRegressor()` now load `ModelVersion.V3_5` unless a `model_path` or another version is given. The previous default, TabPFN-3, stays available through `create_default_for_version(ModelVersion.V3)`. ([#1273](https://github.com/PriorLabs/TabPFN/pull/1273))

### Added

- `InferenceConfig.SOFTMAX_TEMPERATURE` lets a checkpoint carry the softmax temperature it was trained for. `softmax_temperature` now defaults to `"auto"`, meaning "use the checkpoint's value"; passing a float still overrides it for every model, though naming a temperature through both `softmax_temperature` and `inference_config` now raises. Existing checkpoints lack the field and fall back to its default of `0.9`, the value the interface applied before, so nothing changes for them. Ensembling checkpoints that declare different temperatures now raises and asks for one to be passed explicitly. ([#1220](https://github.com/PriorLabs/TabPFN/pull/1220))
- `InferenceConfig.N_ESTIMATORS` lets a checkpoint declare how many estimators to run, and means exactly what the `n_estimators` argument means: an int is used as given and never raised for feature coverage, `"auto"` (the default) means 8 and may be raised. `n_estimators="auto"` now takes the checkpoint's value, so checkpoints without the field behave as before. An explicit `n_estimators` still wins; naming a count both ways, or ensembling checkpoints that disagree on it, raises. ([#1230](https://github.com/PriorLabs/TabPFN/pull/1230))
- `inference_config={"TRANSFORM_DATES": True}` expands a column holding a genuine datetime dtype (`datetime64`, tz-aware, or `period`) into calendar features: the year, the day of year, the seconds since the epoch, and the cyclical month, day and weekday pairs, plus the time of day when the column carries one. Off by default, in which case such a column is refused with a `TabPFNValidationError` naming it. Not run by the fine-tuning estimators. ([#1236](https://github.com/PriorLabs/TabPFN/pull/1236))
- `inference_config={"TRANSFORM_TEXT": True}` expands a text column into numeric features via `skrub.StringEncoder`: tf-idf over its character n-grams, reduced by a truncated SVD to at most `TEXT_N_COMPONENTS` features (30 by default). A column is text when it has pandas' `string` dtype, in any storage, or a pyarrow string dtype, more than `MIN_CARDINALITY_FOR_TEXT` distinct values, and is not declared categorical; an `object` or `category` column is never expanded. An unseen string is encoded by the character n-grams it shares with the training column; a missing value, or a string sharing none, becomes an all-zero row. Off by default, in which case nothing changes: such a column is ordinal-encoded as a high-cardinality category and `fit()` warns about it by name, as before, the warning now pointing at `TRANSFORM_TEXT`. Fitted estimators expose `categorical_features_indices_`, the declared categorical positions in the validated input after any date or text expansion. Not run by the fine-tuning estimators. ([#1240](https://github.com/PriorLabs/TabPFN/pull/1240))
- Add `InferenceConfig.SAMPLE_SUBSAMPLING_METHOD` to choose how rows are drawn per estimator when `SUBSAMPLE_SAMPLES` is set: `"balanced"`, `"stratified"`, or the new `"majority_downsample"`, which groups rows by exact target value, keeps every row outside the single most frequent group, and fills the remaining budget from that majority group. This keeps the whole minority class for imbalanced classification and downsamples the repeated value for zero-inflated regression targets. Targets without a unique majority warn and fall back to the task's default sampling method. The default `"auto"` keeps the previous behavior (stratified for classification, balanced for regression). `TabPFNClassifier.fit_with_differentiable_input` now also uses stratified row subsampling, matching `fit`. ([#1253](https://github.com/PriorLabs/TabPFN/pull/1253))

### Changed

- `clean_data` no longer casts a numeric input to float64; the preprocessing pipeline widens its own copy instead, cutting peak host RAM on a 1M x 2000 float32 fit + predict from 26.1 GB to 15.4 GB with identical outputs. ([#1218](https://github.com/PriorLabs/TabPFN/pull/1218))
- `matplotlib` is now a direct dependency instead of behind the optional `viz` extra (which has been removed), since `skrub` (a new direct dependency, used by upcoming work) already requires it transitively. ([#1222](https://github.com/PriorLabs/TabPFN/pull/1222))
- Widen the `skrub` dependency from the 0.10 series to 0.7 or newer. ([#1231](https://github.com/PriorLabs/TabPFN/pull/1231))
- The out-of-memory error now reports the feature count TabPFN actually ran on rather than the width of the frame passed to `fit`, which can be narrower when date expansion is on. ([#1236](https://github.com/PriorLabs/TabPFN/pull/1236))
- Dates are recognized only from a genuine datetime dtype, never by parsing string columns with `pd.to_datetime()`: a string column that merely looks like a date is read as a plain category or text. The never-consumed `FeatureModality.DATE` has been removed. ([#1236](https://github.com/PriorLabs/TabPFN/pull/1236))
- `load_fitted_tabpfn_model` and the `load_from_fit_state` class methods now default to `device="auto"` instead of `device="cpu"`, so a GPU-fitted estimator no longer silently reloads onto CPU. Pass `device="cpu"` for the old behavior. ([#1243](https://github.com/PriorLabs/TabPFN/pull/1243))
- Declared categoricals are taken at face value: a string column listed in `categorical_features_indices` is categorical at any cardinality, never text, and a pandas `category` column now counts as declared (its position is merged into `categorical_features_indices_`). `MIN_CARDINALITY_FOR_TEXT` only applies to undeclared string columns. ([#1245](https://github.com/PriorLabs/TabPFN/pull/1245))
- Clarify estimator usage guidance for TabPFN-3 and later versions, covering dataset capacity, subsampling, and automatic handling of categorical and missing feature values without manual preprocessing. ([#1247](https://github.com/PriorLabs/TabPFN/pull/1247))
- Relicense the TabPFN code under standard Apache 2.0, removing the additional attribution requirement from the code license. Model weight licenses are unchanged: TabPFN-2 retains its existing Prior Labs License, and TabPFN-2.5, TabPFN-2.6, and TabPFN-3 remain non-commercial. ([#1271](https://github.com/PriorLabs/TabPFN/pull/1271))

### Fixed

- - Fixed importance-based feature subsampling drawing every estimator's non-top
    features independently instead of from a shared round-robin pool, which could
    leave features unseen by any ensemble member even when the combined feature
    budget covered them all. Results change for fits using
    `gini_feature_importance` (directly or via `"auto"` on large, wide datasets). ([#1141](https://github.com/PriorLabs/TabPFN/pull/1141))
- Fix decision-threshold tuning assigning an arbitrary threshold to classes with no rows in the tuning holdout, which heavily boosted the class for `eval_metric='roc_auc'` and suppressed it for the other metrics. Such classes now receive a neutral threshold. ([#1152](https://github.com/PriorLabs/TabPFN/pull/1152))
- Cut `TorchSquashingScaler`'s peak device memory from 13.0x its input to 0.4x for `fit` and 5.8x to 1.0x for `transform`, with byte-identical outputs, so large fits no longer exhaust VRAM. ([#1223](https://github.com/PriorLabs/TabPFN/pull/1223))
- Above 100k rows, importance-based feature subsampling gave every estimator its own feature ranking and its own sampling pool, so some features ended up in no ensemble member at all even when the combined feature budget covered them. A single shared ranking now restores full coverage, and replaces up to `n_estimators` LightGBM fits with one. Results change for `gini_feature_importance` fits (directly or via `"auto"`) above 100k rows. ([#1229](https://github.com/PriorLabs/TabPFN/pull/1229))
- Prevent batched predictions from depending on other datasets' preprocessed feature widths. ([#1233](https://github.com/PriorLabs/TabPFN/pull/1233))
- `get_embeddings` now cleans categorical columns the way `predict` does, from the fitted feature schema rather than from the indices declared in `categorical_features_indices`. ([#1236](https://github.com/PriorLabs/TabPFN/pull/1236))
- `TabPFNRegressor` now reports the dataset sizes in its out-of-memory error. Only `TabPFNClassifier` passed them on, so the regressor's message omitted the "Your sizes" line entirely. ([#1236](https://github.com/PriorLabs/TabPFN/pull/1236))
- Fitting or predicting on a DataFrame with a genuine datetime column beside any other dtype, or with a `timedelta64` or `period` column, no longer aborts with numpy's dtype-promotion error or `Unknown dtype: period[D]`. A datetime or period column is refused with a clear error, or expanded with `TRANSFORM_DATES`; a duration becomes its length in seconds. ([#1236](https://github.com/PriorLabs/TabPFN/pull/1236))
- Fixed `TorchQuantileTransformer`'s sklearn-equivalence test failing on torch 2.14. torch 2.14 derives the sample index for a quantile in double precision, so the transformer's float32 quantile positions can land just short of an exact order statistic and get interpolated instead, shifting transformed values by up to 1.1e-4 where two neighbouring samples are close together. The test's tolerance now accommodates that; the transform still runs in float32, since computing the fit in float64 would cost performance in the pipeline for a difference this small. ([#1238](https://github.com/PriorLabs/TabPFN/pull/1238))
- Fixed saving a fitted estimator whose `device` is a `torch.device` (or a sequence of them), which raised `TypeError: Object of type device is not JSON serializable`. ([#1243](https://github.com/PriorLabs/TabPFN/pull/1243))
- numpy arrays of strings are accepted as input at fit and predict, like `object` arrays and DataFrames. ([#1246](https://github.com/PriorLabs/TabPFN/pull/1246))
- TabPFN-3.5 models work with the decoder-head readout in `tabpfn-extensions`. ([#1274](https://github.com/PriorLabs/TabPFN/pull/1274))
- TabPFN-3.5 gives correct predictions with `inference_precision=torch.float16` on torch 2.5 to 2.8, where it returned near-uniform probabilities, and computes in float64 throughout when `inference_precision=torch.float64` is set. ([#1275](https://github.com/PriorLabs/TabPFN/pull/1275))

### Deprecated

- Passing an `InferenceConfig` object as `inference_config` is deprecated and now emits a `FutureWarning`. Unlike a dict, which overrides only the keys it names, an object replaces the checkpoint's config as a whole, so every field it does not set takes a class default rather than the checkpoint-specific value — which can silently degrade predictions. Pass a dict of just the settings you want to change; `dataclasses.asdict(config)` reproduces the old behavior for callers that do want a full replacement. ([#1224](https://github.com/PriorLabs/TabPFN/pull/1224))


## [8.5.0] - 2026-08-27

### Breaking Changes

- Cache the decoder keys instead of the train embeddings. ` get_embeddings(model, X_test, data_source="train")` is not supported with cached infernce anymore. ([#1189](https://github.com/PriorLabs/TabPFN/pull/1189))
- `tabpfn.model_loading.download_all_models()` now raises an exception if one or more of the models fails to download. It will still download all possible models before raising the exception. ([#1195](https://github.com/PriorLabs/TabPFN/pull/1195))

### Added

- `fit()` now recognizes a date-like string column internally, though nothing yet expands it into calendar features: it is still read as a plain category or text. We also added `InferenceConfig.MIN_CARDINALITY_FOR_TEXT`, to differentiate between category-vs-text and category-vs-number decisions; they default to the same value, since we are still not handling text. ([#1205](https://github.com/PriorLabs/TabPFN/pull/1205))

### Changed

- Reduced peak host memory during preprocessing: the ensemble preprocessor no longer rebuilds the feature matrix in steps that cannot change it, taking transient RSS from 42.7 GB to 12.0 GB (-72%), and wall time with it, on a 666,667 x 2,000 float64 fit. Preprocessed outputs are unchanged. ([#1186](https://github.com/PriorLabs/TabPFN/pull/1186))
- Reduced peak host memory during preprocessing for tables with categorical columns: the reshape and ordinal-encoding steps no longer rebuild the feature matrix to reorder it or to encode part of it, taking transient RSS from 3.33 GB to 2.80 GB (-16%) on a 333,333 x 400 half-categorical fit. Preprocessed outputs are unchanged. ([#1187](https://github.com/PriorLabs/TabPFN/pull/1187))
- Speed up modality detection on large string columns. Deciding whether a column holds numbers or dates now stops at the first value that does not parse within a 1024-row prefix, instead of parsing every row first. Detection of a 1-million-row free-text column drops from roughly 14 seconds to under 20 milliseconds; the answers are unchanged. ([#1208](https://github.com/PriorLabs/TabPFN/pull/1208))

### Fixed

- Fix an "illegal memory access" crash in the backward pass when fine-tuning on large batches: FlashAttention's backward indexes its workspace with 32-bit integers, so the batch is now chunked to keep each call inside that range. ([#1184](https://github.com/PriorLabs/TabPFN/pull/1184))
- Fix `fit_mode="fit_with_cache"` raising `TypeError: forward() missing 1 required positional argument: 'task_type'` for architectures whose forward pass takes a `task_type`: the KV cache build now forwards it, like the prediction paths already did. ([#1197](https://github.com/PriorLabs/TabPFN/pull/1197))
- `fit()` no longer crashes the interpreter outright on a table whose text column holds a hash-like value such as `"8e2569614270f3d8b9e7038efac9f116"`. Modality detection asked `pandas.to_numeric` whether a column was numeric; below pandas 3.0 that function has a signed 32-bit integer overflow in its scientific-notation parser and segfaults on a string whose exponent lands in `[2**31, 2**32)` ([pandas#63650](https://github.com/pandas-dev/pandas/issues/63650), fixed upstream in pandas 3.0). A segfault cannot be caught with `try`/`except`, so below pandas 3.0 the check now reads one value at a time with Python's built-in `float`, which does not share the bug. On pandas 3.0 and later the check is unchanged. ([#1203](https://github.com/PriorLabs/TabPFN/pull/1203))
- Fix `TabPFNRegressor` rejecting a checkpoint whose config also describes a classification head: the criterion now follows the task the estimator is built for rather than being inferred from `max_num_classes`. Loading a regression checkpoint into `TabPFNClassifier` now raises instead of silently building an unused bar distribution. ([#1204](https://github.com/PriorLabs/TabPFN/pull/1204))


## [8.4.0] - 2026-08-19

### Added

- `TabPFNRegressor` now accepts `eval_metric` and `tuning_config` arguments: passing `tuning_config={"calibrate_temperature": True}` makes `fit()` calibrate the temperature of the aggregated ensemble distribution on a holdout, sharpening or widening the predicted distribution as the data demands and improving every `predict()` output type, including the predicted quantiles. Set `eval_metric` to `"nll"` (the default, negative log-likelihood), `"crps"` (continuous ranked probability score, the same implementation used by the finetuning loss) to choose which quantity the calibration optimises; they weight the predicted distribution differently and pick noticeably different temperatures, so pick the metric you will be judged by. ([#1172](https://github.com/PriorLabs/TabPFN/pull/1172))
- In the previous setup, all GPUs in finetuning with DDP held all activations of all estimators in memory. This PR divides estimator activations across the available GPUs. ([#1182](https://github.com/PriorLabs/TabPFN/pull/1182))

### Changed

- The temperature grid searched when calibrating `TabPFNClassifier`'s softmax temperature now contains 1.0 exactly, so calibration can leave a distribution untouched. Previously the grid straddled 1.0 without including it, meaning a calibrated model always applied some correction even when none was warranted. Calibrated temperatures may therefore differ slightly from previous releases. ([#1172](https://github.com/PriorLabs/TabPFN/pull/1172))
- `fit()` cleans large tables with far less memory and time: the redundant float64 copies are gone, cutting both transient memory and wall time by about two thirds on a 5.3 GB all-numeric table. ([#1173](https://github.com/PriorLabs/TabPFN/pull/1173))
- `fit()` uses less memory on tables with categorical columns: the encoded array is now assembled in place instead of being stacked and then reordered, cutting transient memory by about a quarter on a half-string table. ([#1174](https://github.com/PriorLabs/TabPFN/pull/1174))
- `fit()` no longer slows to a crawl on wide tables with categorical columns under pandas < 3: the dtype casts no longer rebuild the frame one column at a time, which took minutes on a 333,333 x 400 table and now takes seconds. ([#1180](https://github.com/PriorLabs/TabPFN/pull/1180))
- Reduce peak GPU memory during KV-cache construction by quantizing layers as they are built and temporarily staging completed estimator caches on CPU in memory-saving mode. ([#1183](https://github.com/PriorLabs/TabPFN/pull/1183))

### Fixed

- `TabPFNRegressor.predict_batched` now raises `NotImplementedError` when the estimator was constructed with a `tuning_config`, instead of silently returning uncalibrated predictions. The ensemble temperature is calibrated on each dataset's own holdout, so a fused batch has no single temperature to apply; score such datasets individually with `predict`. This matches the existing guard in `TabPFNClassifier.predict_proba_batched`. ([#1172](https://github.com/PriorLabs/TabPFN/pull/1172))


## [8.3.0] - 2026-08-12

### Added

- Fine-tuning now supports `validation_frequency` to run validation and early-stopping checks every N epochs. ([#811](https://github.com/PriorLabs/TabPFN/pull/811))
- Add `ManyClassDecoder.attention_weights`, the canonical per-training-row attention distribution of the multiclass decoder head, so interpretability tooling can read out which training rows drive a prediction without reimplementing the head's internal forward pass. The method exists only on multiclass models that use this decoder. ([#1142](https://github.com/PriorLabs/TabPFN/pull/1142))
- Add fp8 kv cache dtype. ([#1157](https://github.com/PriorLabs/TabPFN/pull/1157))
- `fit()` now warns when a column of `X` looks like free text. ([#1159](https://github.com/PriorLabs/TabPFN/pull/1159))
- Add an opt-in built-model cache to `load_model`, enabled via the `TABPFN_MODEL_CACHE_SIZE` environment variable (default off). When set, repeated loads of the same checkpoint reuse the constructed model instead of rebuilding the architecture and re-running `load_state_dict`. Only the non-mutating (`cache_trainset_representation=False`) build is cached. ([#1162](https://github.com/PriorLabs/TabPFN/pull/1162))
- Add `TabPFNRegressor.predict_batched`, the regression counterpart to `TabPFNClassifier.predict_proba_batched`. It preprocesses each `(X_train, y_train, X_test)` triple exactly as `fit` + `predict` does, stacks the datasets on the model's batch dimension and scores them with a single fused forward per estimator, then decodes each dataset with its own target standardisation and per-estimator border transforms. Returns one entry per dataset in input order, each with the same structure `predict` would return for that dataset. Datasets must share array shapes; constant-target datasets are answered analytically.

  Both batched methods now raise `NotImplementedError` for `inference_precision=torch.float64` instead of silently computing the fused forward at float32 and returning float32-precision results. ([#1164](https://github.com/PriorLabs/TabPFN/pull/1164))
- Add an attention-backend registry; the in-tree FA3/torch-MPS/MLX paths now route through it. Behavior unchanged unless a backend is registered. ([#1165](https://github.com/PriorLabs/TabPFN/pull/1165))
- Add a test that `enable_torch_compile` traces tabpfn without graph breaks. ([#1166](https://github.com/PriorLabs/TabPFN/pull/1166))

### Changed

- Speed up cached prediction on Hopper GPUs with FlashAttention-3 installed, by splitting attention over the key/value sequence when few test rows attend over a large training cache. ([#1168](https://github.com/PriorLabs/TabPFN/pull/1168))
- `n_estimators` now defaults to `"auto"` on `TabPFNClassifier` and `TabPFNRegressor`. Feature-coverage auto-scaling (raising `n_estimators` on wide datasets so every feature is seen by some estimator) applies only to `"auto"` — an explicitly passed `n_estimators` is always used exactly as given, and warns at fit time if it is too small for every feature to be covered. ([#1171](https://github.com/PriorLabs/TabPFN/pull/1171))

### Fixed

- Fix activation checkpointing during v2, v2.5, and v2.6 fine-tuning after the state-container memory optimization. ([#1138](https://github.com/PriorLabs/TabPFN/pull/1138))
- - Fixed `fit()` crashing during temperature calibration or threshold tuning
    (`tuning_config`) when a rare class is absent from the tuning holdout, by
    passing the full label set to `log_loss` explicitly.
  - Fixed `fit()` crashing when `random_state` is a `np.random.Generator` and
    tuning is enabled, by converting the generator to a static seed before it
    reaches `StratifiedKFold`.

  ([#1140](https://github.com/PriorLabs/TabPFN/pull/1140))
- fixed the randomness in the truncated SVD to make runs more reproducible. ([#1167](https://github.com/PriorLabs/TabPFN/pull/1167))
- Fixed the many class decoder to only work with the relevant class count. ([#1175](https://github.com/PriorLabs/TabPFN/pull/1175))
- Skip the Claude code review workflow on bot-authored release PRs, which previously failed the `claude-review` check on every release. ([#1177](https://github.com/PriorLabs/TabPFN/pull/1177))

### Deprecated

- `auto_scale_n_estimators` is deprecated and will be removed in v9. It only ever applied to `n_estimators="auto"`, where `auto_scale_n_estimators=False` is equivalent to passing `n_estimators=8`; pass an explicit `n_estimators` instead to opt out of feature-coverage scaling. Passing `False` now emits a `FutureWarning` at fit time. ([#1171](https://github.com/PriorLabs/TabPFN/pull/1171))


## [8.2.0] - 2026-07-28

### Added

- Add `examples/input_gradients.py` showing how to extract gradients of TabPFN predictions with respect to the input data via `differentiable_input=True` on the breast-cancer dataset. ([#1128](https://github.com/PriorLabs/TabPFN/pull/1128))

### Changed

- Improved fine-tuning: retuned the example scripts (Higgs test AUC 0.8247 → 0.8322, California housing test MSE 0.1350 → 0.1328), `validation_split_ratio=None`/`0` now disables validation entirely, best-checkpoint saving now only applies with `early_stopping=True`, and small remainder data chunks no longer crash the context/query split. ([#1101](https://github.com/PriorLabs/TabPFN/pull/1101))
- Run the consistency tests with float64 inference precision and regenerate the reference predictions, reducing floating-point divergence across hardware/BLAS backends. ([#1111](https://github.com/PriorLabs/TabPFN/pull/1111))
- Expose the `kv_cache_dtype` as explicit argument. ([#1120](https://github.com/PriorLabs/TabPFN/pull/1120))
- `inference_precision="auto"` now uses bfloat16 autocast on CPUs with native bf16 support (Intel AMX / AVX512-BF16, AMD Zen 4+), giving ~2x faster CPU inference at unchanged accuracy. CPUs without fast bf16 keep running in float32. ([#1122](https://github.com/PriorLabs/TabPFN/pull/1122))
- Raised the default CPU sample limit from 1000 to 5000 for the v3 model (other versions keep the 1000 limit). With bf16 autocast on modern CPUs, v3 inference on datasets up to 5000 rows now runs in a reasonable time (~30s at 5000 rows). The "may be slow" warning threshold scales with the limit (1000 for v3, 200 otherwise). The override (`ignore_pretraining_limits=True` / `TABPFN_ALLOW_CPU_LARGE_DATASET=1`) is unchanged. ([#1123](https://github.com/PriorLabs/TabPFN/pull/1123))
- Enabled autocast also for mps. ([#1124](https://github.com/PriorLabs/TabPFN/pull/1124))
- Changed the minimal required version of torch to use MPS to 2.6 ([#1129](https://github.com/PriorLabs/TabPFN/pull/1129))
- Speed up preprocessing for large number of features ([#1136](https://github.com/PriorLabs/TabPFN/pull/1136))
- Speedup preprocessing for large numeric columns. ([#1137](https://github.com/PriorLabs/TabPFN/pull/1137))

### Fixed

- Fixed a `RuntimeWarning: overflow encountered in cast` in `SafePowerTransformer`'s
    Yeo-Johnson inverse transform, caused by the clip bound being computed in the
    output dtype instead of float64. ([#1105](https://github.com/PriorLabs/TabPFN/pull/1105))
- Fix timing on GPU to reflect full GPU work. ([#1113](https://github.com/PriorLabs/TabPFN/pull/1113))
- Fix `_repair_borders` widening the top bar-distribution border downwards for negative targets, which left the borders non-ascending when a quantile target transform collapsed the top gap. ([#1127](https://github.com/PriorLabs/TabPFN/pull/1127))


## [8.1.0] - 2026-07-13

### Added

- KV Cache support for 2.5 and 2.6 single file models. ([#1039](https://github.com/PriorLabs/TabPFN/pull/1039))
- Add `TabPFNClassifier.predict_proba_batched(X_list, y_list, X_test_list)` to score several independent datasets in a single fused forward per estimator (stacking them on the model's batch dimension), equivalent to fitting and predicting each dataset separately but much faster when launching many small predicts. ([#1045](https://github.com/PriorLabs/TabPFN/pull/1045))
- Add an opt-in `PASSTHROUGH_INF` inference-config option (default `False`), set via the `inference_config` argument of `TabPFNClassifier`/`TabPFNRegressor` (or, for the finetuned estimators, via the `inference_config` entry of their `extra_*_kwargs`). When enabled, `±inf` values are no longer rejected during `fit()`/`predict()`; they are carried through preprocessing (replaced with `NaN` for the steps that cannot handle them and restored afterwards) so they reach the model, which handles them natively. ([#1055](https://github.com/PriorLabs/TabPFN/pull/1055))
- README architecture and attention diagrams for TabPFN-3 (Prior Labs colour scheme). ([#1060](https://github.com/PriorLabs/TabPFN/pull/1060))
- Add `calculate_cache_size` for TabPFN v3 to compute the resident cache memory (ICL KV cache, decoder activations, distribution-embedder inducing states, and scaler stats) for a given train-set size, column count, ensemble size, and dtype — without running inference. ([#1087](https://github.com/PriorLabs/TabPFN/pull/1087))
- Add a public `tabpfn.finetuning.main_process_first()` context manager for multi-GPU (`torchrun`) scripts: the main process runs the with-block first while the other ranks wait at a barrier, then the other ranks run it — useful for one-time work such as dataset downloads that should warm a shared cache. The process group it initializes is reused by the subsequent `fit()`. ([#1094](https://github.com/PriorLabs/TabPFN/pull/1094))
- Chunk large test sets during cached (`fit_mode="fit_with_cache"`) inference to bound peak GPU memory, controlled by the new `TABPFN_MAX_BATCHED_TEST_ROWS` setting (default `32768`; set to `0` to disable). Chunking is mathematically equivalent. ([#1096](https://github.com/PriorLabs/TabPFN/pull/1096))

### Changed

- TabPFN-2 and TabPFN2.5 now use the single file implementation, deprecate 'base'. ([#1052](https://github.com/PriorLabs/TabPFN/pull/1052))
- Fine-tuning now targets the package default model version (`settings.tabpfn.model_version`) instead of a hardcoded older one, and `FinetunedTabPFNClassifier`/`FinetunedTabPFNRegressor` accept an optional `model_version` to override it — so a fine-tuned model is no longer silently compared against a different-generation base. ([#1064](https://github.com/PriorLabs/TabPFN/pull/1064))
- Reduce memory usage for v2.x architectures. Enable flash attention on MPS for v2_6. ([#1070](https://github.com/PriorLabs/TabPFN/pull/1070))

### Fixed

- Add `TabPFNRegressor.fit_with_differentiable_input(X, y)` so gradients can flow from a downstream loss back through the regressor into upstream torch modules feeding `X` (and `y`, when it carries grads). Mirrors the existing classifier-side path — previously `TabPFNRegressor.fit` raised `ValueError("Differentiable input is not supported for regressors yet.")` and there was no differentiable counterpart. ([#923](https://github.com/PriorLabs/TabPFN/pull/923))
- Support save/load for estimators fitted with `fit_mode="fit_with_cache"`. Previously `save_fit_state` / `load_from_fit_state` raised `NotImplementedError` for KV-cache inference engines. ([#977](https://github.com/PriorLabs/TabPFN/pull/977))
- Fix `save_fitted_tabpfn_model`/`save_fit_state` moving the live estimator's bar distribution modules to CPU, which broke subsequent `predict` calls (e.g. `output_type="median"`/`"quantiles"`) on CUDA/MPS devices. ([#1030](https://github.com/PriorLabs/TabPFN/pull/1030))
- Fixed `AdaptiveQuantileTransformer` losing `output_distribution` and `random_state` when cloned by sklearn (e.g. inside `ColumnTransformer.fit`), which made the `quantile_norm*` presets silently produce uniform output. All transformers now run sklearn's standard estimator checks. ([#1031](https://github.com/PriorLabs/TabPFN/pull/1031))
- Fixed `fit()` hanging forever when stratified row subsampling allocates a class more slots than it has rows (e.g. an ultra-rare class with `SUBSAMPLE_SAMPLES` set); such classes are now minimally oversampled instead. ([#1034](https://github.com/PriorLabs/TabPFN/pull/1034))
- Fixed `norm_and_kdi` returning a feature schema that undercounts the output columns: the FeatureUnion emits two columns per input column, so the schema and `num_added_features` under-reported, letting the ensemble's feature-budget planning silently exceed `max_features_per_estimator`. ([#1035](https://github.com/PriorLabs/TabPFN/pull/1035))
- Fixed an inverted `enable_gqa` condition in the torch-MPS attention fast path that would crash every forward of models with asymmetric query/KV head counts (including the default TabPFN v3 checkpoint) on Apple Silicon once torch satisfies the MPS flash-attention version gate (>= 2.13). ([#1037](https://github.com/PriorLabs/TabPFN/pull/1037))
- Fix fitted model saving for paths whose parent directories contain `.tabpfn_fit`. ([#1048](https://github.com/PriorLabs/TabPFN/pull/1048))
- Fix the README's save/load example to call `save_tabpfn_model(reg, ...)` with the estimator instead of `reg.model_`, which would have raised at runtime. ([#1053](https://github.com/PriorLabs/TabPFN/pull/1053))
- Remove all-NaN columns as constant features so they no longer leak NaNs into downstream preprocessing. ([#1061](https://github.com/PriorLabs/TabPFN/pull/1061))
- Fine-tuning with early stopping no longer returns a model worse than the base when no epoch improves over the default; the original weights are now restored. ([#1064](https://github.com/PriorLabs/TabPFN/pull/1064))
- Fix the README save/load FAQ to render correctly on GitHub (replace Sphinx `:func:` roles with code spans) and document the `TABPFN_MPS_MEMORY_FRACTION` environment variable. ([#1065](https://github.com/PriorLabs/TabPFN/pull/1065))
- Fix incorrect model output on MacOS 26 on M1 when using the MPS device. ([#1077](https://github.com/PriorLabs/TabPFN/pull/1077))
- Fix `predict_proba_batched` raising `RuntimeError: mat1 and mat2 must have the same dtype, but got Half and Float` under `inference_precision=torch.float16` on GPU. The batched inference engine now casts the model to the forced dtype, not just the inputs. ([#1083](https://github.com/PriorLabs/TabPFN/pull/1083))
- Fix the fine-tuning examples crashing or redundantly downloading their dataset once per rank when launched with `torchrun --nproc-per-node=N` on a cold sklearn cache; the dataset fetch is now wrapped in `main_process_first()` so only the main process downloads. ([#1094](https://github.com/PriorLabs/TabPFN/pull/1094))
- Fix cross-device save/load tests failing on GPU by only requiring functional equivalence, not bit-identical predictions, across devices. ([#1097](https://github.com/PriorLabs/TabPFN/pull/1097))
- Fix Windows CI crash (illegal instruction) by skipping the bfloat16 autocast KV-cache test on Windows without CUDA. ([#1103](https://github.com/PriorLabs/TabPFN/pull/1103))

### Deprecated

- Remove base architecture - per-model file implementations are now the single source of truth. ([#1056](https://github.com/PriorLabs/TabPFN/pull/1056))
- Remove the now unused InferenceEngineCacheKV. All models now use InferenceEngineExplicitKVCache. ([#1057](https://github.com/PriorLabs/TabPFN/pull/1057))


## [8.0.8] - 2026-06-10

### Breaking Changes

- Dropped support for Python 3.9; the minimum required version is now Python 3.10. The `eval-type-backport` dependency (only needed on 3.9) has been removed. ([#1038](https://github.com/PriorLabs/TabPFN/pull/1038))

### Added

- Add a single file implementation of TabPFNv2. Not activated by default yet. ([#995](https://github.com/PriorLabs/TabPFN/pull/995))
- Add a `keep_cache_on_device` option to `TabPFNClassifier`/`TabPFNRegressor` (defaults to `True`). When `fit_mode="fit_with_cache"`, setting it to `False` offloads each per-estimator KV cache to CPU as it is built and moves it back to the device on demand, lowering resident device memory at the cost of per-call transfers. ([#1009](https://github.com/PriorLabs/TabPFN/pull/1009))
- Added official support for Python 3.14 (already exercised by the CI test matrix). ([#1038](https://github.com/PriorLabs/TabPFN/pull/1038))

### Changed

- Improve peak memory of single file model implementations. ([#1019](https://github.com/PriorLabs/TabPFN/pull/1019))
- Removed the `per_feature` option from `PreprocessorConfig.name`. ([#1036](https://github.com/PriorLabs/TabPFN/pull/1036))

### Fixed

- Fixed regressor ensemble members sharing a single mutable `target_transform` instance. With in-process preprocessing (`n_preprocessing_jobs=1`), each member's in-place fit clobbered the fitted state of the others, silently corrupting predictions whenever members were fitted on different targets (e.g. with row subsampling active). Each ensemble config now owns a deep copy of the transform. ([#1029](https://github.com/PriorLabs/TabPFN/pull/1029))
- Fixed two GPU-preprocessing divergences from the CPU reference: `TorchSoftClipOutliers` silently skipped outlier clipping when predicting a single sample in KV-cache mode (predictions depended on test batch size), and `TorchAddSVDFeaturesStep` added an SVD column for single-feature datasets where the CPU pipeline adds none (predictions differed between `ENABLE_GPU_PREPROCESSING` on and off). ([#1033](https://github.com/PriorLabs/TabPFN/pull/1033))
- Fixed a fit-time crash when a DataFrame mixed a plain numpy `bool` column with a non-numeric string column (string-valued `category` or pandas `string` dtype). `coerce_nullable_dtypes_to_numpy` now coerces numpy `bool` columns to float64, not only nullable extension dtypes. ([#1040](https://github.com/PriorLabs/TabPFN/pull/1040))


## [8.0.7] - 2026-06-08

### Changed

- At predict time, an encoded column whose dtype differs from fit is now coerced to its fit-time dtype (and warns). For a numeric-categorical column arriving as strings, numeric-looking strings (`"1.0"`) now match their fit category instead of all being treated as unseen. ([#1015](https://github.com/PriorLabs/TabPFN/pull/1015))

### Fixed

- Fix a crash in the chunked-inference OOM recovery path that called `torch.mps.empty_cache()` unconditionally, raising `Cannot execute emptyCache() without MPS backend` on non-MPS devices (CUDA GPUs, CPU-only Linux) and turning a recoverable out-of-memory into a hard failure. ([#1007](https://github.com/PriorLabs/TabPFN/pull/1007))
- Fixed two crashes from inconsistent column dtypes: `fit` raising `Cannot cast object dtype to float64` when a nullable extension dtype (`Int64`/`Float64`/`boolean`) sits next to a string categorical column, and `predict` raising a `TypeError` when a column was string/categorical at fit but arrives numeric. ([#1015](https://github.com/PriorLabs/TabPFN/pull/1015))


## [8.0.6] - 2026-06-03

### Added

- Add `auto_scale_n_estimators` constructor argument (default `True`) to auto-scale `n_estimators` for full feature coverage on wide datasets, capped at 32. ([#1000](https://github.com/PriorLabs/TabPFN/pull/1000))


## [8.0.5] - 2026-06-03

### Fixed

- Fixed a `could not convert string to float` crash when a feature declared categorical via `categorical_features_indices` is all-missing during fit but has real string values at predict. Such columns are now kept categorical instead of being demoted to a constant numeric column, so they route through the ordinal encoder consistently between fit and predict. ([#1002](https://github.com/PriorLabs/TabPFN/pull/1002))


## [8.0.4] - 2026-06-03

### Added

- Add SafeTensors checkpoint loading. TabPFN can now load model checkpoints from `.safetensors` files in addition to the legacy `.ckpt` format, with non-tensor metadata (architecture name, model config, inference config) embedded in the safetensors header. ([#981](https://github.com/PriorLabs/TabPFN/pull/981))
- Register `tabpfn-v3-classifier-v3_20260506_ood.ckpt` and `tabpfn-v3-regressor-v3_20260506_ood.ckpt` so they can be loaded from Hugging Face by filename. ([#982](https://github.com/PriorLabs/TabPFN/pull/982))
- Add a visualisation utility to plot the predicted distribution (regression) in `tabpfn.visualization` ([#987](https://github.com/PriorLabs/TabPFN/pull/987))

### Changed

- Remove the feature selection cell from the TabPFN_Demo_Local example notebook. ([#978](https://github.com/PriorLabs/TabPFN/pull/978))
- Quantize KV cache to int8 for `fit_mode="fit_with_cache"` on TabPFN-3 models. Reduces ICL KV cache memory ~2 with no accuracy loss. ([#983](https://github.com/PriorLabs/TabPFN/pull/983))

### Fixed

- Fixed a `could not convert string to float` crash when a categorical/string feature is all-missing during fit but has real string values at predict, caused by a fit/predict dtype-routing asymmetry in the ordinal encoder. ([#992](https://github.com/PriorLabs/TabPFN/pull/992))


## [8.0.3] - 2026-05-16

### Changed

- Significantly reduced `import tabpfn` time (roughly halved: ~2.4s → ~1.1s warm, and ~9s → ~5s on a cold first import) by no longer importing `torch._dynamo`/`torch._inductor` or scikit-learn's estimator-check test machinery at import time. ([#972](https://github.com/PriorLabs/TabPFN/pull/972))


## [8.0.2] - 2026-05-13

### Added

- Add flash attention support for MPS to reduce memory usage. Remove attention_backend. ([#949](https://github.com/PriorLabs/TabPFN/pull/949))

### Changed

- Modernized the SHAP / Shapley Values section in `TabPFN_Demo_Local.ipynb` to use `shapiq` (with TabPFN's KV cache enabled), and made small fixes to the feature-selection, time-series, and causal-inference sections. ([#960](https://github.com/PriorLabs/TabPFN/pull/960))


## [8.0.1] - 2026-05-12

### Fixed

- Remove warning about SVD falling back to CPU on MPS. ([#957](https://github.com/PriorLabs/TabPFN/pull/957))


## [8.0.0] - 2026-05-12

### Breaking Changes

- **Major release**: TabPFN-3 is now the default model. New users and existing users who do not pin a model will automatically get TabPFN-3 going forward. To use a previous model version, use the `create_default_for_version()` classmethod on `TabPFNClassifier` / `TabPFNRegressor`, or pass an explicit `model_path` to the estimator constructor to pin a specific model file. ([#948](https://github.com/PriorLabs/TabPFN/pull/948))

### Added

- Add opt-in feature subsampling strategies across ensemble members when the number of features exceeds `max_features_per_estimator`. Set `FEATURE_SUBSAMPLING_METHOD` in the inference config to one of `"random"` (default), `"balanced"`, or `"constant_and_balanced"`. ([#851](https://github.com/PriorLabs/TabPFN/pull/851))
- Add enable_torch_compile to PerformanceOptions. ([#879](https://github.com/PriorLabs/TabPFN/pull/879))
- Add GPU preprocessing pipeline that runs feature transformations (quantile normalization, SVD) directly on the GPU as part of the model forward pass. ([#884](https://github.com/PriorLabs/TabPFN/pull/884))
- Add `get_inference_config()` method to `TabPFNClassifier` and `TabPFNRegressor`. This method loads the model checkpoint if needed and returns the active `InferenceConfig`, allowing inspection of preprocessing and inference settings before calling `fit()`. ([#890](https://github.com/PriorLabs/TabPFN/pull/890))
- Add an optional `show_progress_bar` flag to TabPFN classifier and regressor inference, defaulting to `False`. ([#899](https://github.com/PriorLabs/TabPFN/pull/899))
- Add a nightly workflow that reproduces every example notebook's pip-install sequence in a fresh venv and asserts `tabpfn` resolves to the latest PyPI release. ([#901](https://github.com/PriorLabs/TabPFN/pull/901))
- Add `gini_feature_importance` and `gini_feature_importance_lightgbm` as new `FEATURE_SUBSAMPLING_METHOD` options. Both rank features by importance and always include the top-K most predictive features per estimator when the dataset exceeds `max_features_per_estimator`. LightGBM is an optional dependency (`pip install tabpfn[lightgbm]`). ([#908](https://github.com/PriorLabs/TabPFN/pull/908))
- Add TabPFN v3 support: `TabPFNClassifier` and `TabPFNRegressor` now support `ModelVersion.V3`, including `create_default_for_version(ModelVersion.V3)` and explicit v3 model paths. ([#909](https://github.com/PriorLabs/TabPFN/pull/909))
- Add `auto` as a new `FEATURE_SUBSAMPLING_METHOD` option. When selected, it automatically uses `gini_feature_importance` (LightGBM-based) for datasets with more than 100k samples where feature subsampling is needed, and falls back to `balanced` otherwise. LightGBM is now a required dependency (previously optional via `pip install tabpfn[lightgbm]`). ([#913](https://github.com/PriorLabs/TabPFN/pull/913))
- Add `embedding_dim` abstract property to the `Architecture` interface, exposing the output embedding dimension for all architecture implementations. ([#924](https://github.com/PriorLabs/TabPFN/pull/924))
- Stratified row subsampling for the classifier: when `SUBSAMPLE_SAMPLES` is set, each ensemble member now draws rows that preserve the original class proportions, using a balanced round-robin pool per class to ensure uniform row coverage across estimators. ([#928](https://github.com/PriorLabs/TabPFN/pull/928))
- Add opt-in FlashAttention-3 backend selector for v3 (`PerformanceOptions.attention_backend`). On Hopper GPUs, "auto" routes to FA3 once the sequence length amortises FA3's dispatch overhead; otherwise falls back to PyTorch SDPA. ([#935](https://github.com/PriorLabs/TabPFN/pull/935))
- Auto-scale `n_estimators` at fit time so every feature is covered by at least one ensemble member. The effective count is exposed as `n_estimators_`; a `UserWarning` is emitted when scaling triggers. ([#937](https://github.com/PriorLabs/TabPFN/pull/937))
- Add `TorchSquashingScaler` and `TorchSquashingScalerStep` — a torch implementation of `SquashingScaler` mirroring the CPU version. ([#938](https://github.com/PriorLabs/TabPFN/pull/938))
- Run SVD on GPU when `enable_gpu_preprocessing=True` by pre-warming PyTorch's LAPACK lazy wrapper on the main thread before parallel dispatch to avoid a multi-GPU race in `torch.svd_lowrank` -> `torch.linalg.qr`. ([#941](https://github.com/PriorLabs/TabPFN/pull/941))
- Schedule the squashing scaler on GPU when the configuration is eligible. This makes the preprocessing significantly faster. ([#944](https://github.com/PriorLabs/TabPFN/pull/944))

### Changed

- Introduces balanced subsampling of features for improved performance for datasets with large number of features. Results may vary slightly because of different seeds. ([#851](https://github.com/PriorLabs/TabPFN/pull/851))
- Model checkpoint caching now automatically invalidates when the file on disk changes (detected via mtime and size), so replaced checkpoints (e.g. during finetuning) are always reloaded. ([#863](https://github.com/PriorLabs/TabPFN/pull/863))
- Row subsampling across ensemble members now uses round-robin balanced sampling. This replaces the previous random sampling approach. ([#886](https://github.com/PriorLabs/TabPFN/pull/886))
- Remove unused v2.6 defaults from `InferenceConfig.get_default()`. V2.6 checkpoints always embed their own `InferenceConfig`, so these defaults were never used at inference time. The v2.6 preprocessor config factories are also removed from `tabpfn.preprocessing`. ([#890](https://github.com/PriorLabs/TabPFN/pull/890))
- Renamed `InferenceConfig.CONSTANT_FEATURE_COUNT` to `FEATURE_SUBSAMPLING_CONSTANT_FEATURE_COUNT` to better reflect its purpose. Old checkpoints that store the previous key name are migrated transparently on load. ([#900](https://github.com/PriorLabs/TabPFN/pull/900))
- Updated copyright year to 2026 and consolidated the `authors` field in `pyproject.toml` to a single Prior Labs entry. ([#916](https://github.com/PriorLabs/TabPFN/pull/916))
- Speed up `ReshapeFeatureDistributionsStep` ~2x on large numerical workloads (~1670 ms → ~870 ms on 100k×100): inline `SquashingScaler`'s robust/minmax branches into a single `nanpercentile` pass, and call `ColumnTransformer.fit_transform` once instead of `fit` + `transform` (sklearn's `fit` already runs the transform internally). Behavior unchanged. ([#938](https://github.com/PriorLabs/TabPFN/pull/938))
- Keep the inference cache on the GPU by default when `fit_mode="fit_with_cache"`, avoiding host/device transfers on each predict call. The per-estimator KV caches are reachable via `model.executor_.kv_caches`. ([#942](https://github.com/PriorLabs/TabPFN/pull/942))
- Clean up README and inline references to removed/deprecated tabpfn-extensions modules (`rf_pfn`, `post_hoc_ensembles`, `hpo`) and the retired `large_datasets` example. Drops the now-stale workflow mermaid diagram, updates the OOM error message to link to the Models page, and removes the unused `AutoTabPFNClassifier` import from the Colab demo notebook. ([#945](https://github.com/PriorLabs/TabPFN/pull/945))

### Fixed

- Fix inference precision to respect force_inference_dtype in KV cache engine and skip thinking tokens during cache-building. ([#802](https://github.com/PriorLabs/TabPFN/pull/802))
- Reduce TabPFNRegressor peak GPU memory at large test-set sizes by chunking the row dimension inside `translate_probs_across_borders`. Output is unchanged; peak drops ~60% at `n_test=250k` (57.6 GB → 22.8 GB on an H100). ([#882](https://github.com/PriorLabs/TabPFN/pull/882))
- Fix v2.6 producing near-random outputs on Apple Silicon (MPS). `F.scaled_dot_product_attention` on MPS silently returns wrong values for non-contiguous q/k/v (upstream: pytorch/pytorch#181133); we now force contiguity before the call. Iris multiclass accuracy on MPS: 0.48 → 0.98. ([#888](https://github.com/PriorLabs/TabPFN/pull/888))
- Fix `FinetunedTabPFNClassifier`/`FinetunedTabPFNRegressor` dropping pandas feature names from the final inference model. The raw training inputs are now retained so the fitted inference estimator records `feature_names_in_`, and calling `predict_proba`/`predict` with a DataFrame no longer triggers spurious sklearn feature-name warnings. ([#892](https://github.com/PriorLabs/TabPFN/pull/892))
- Adapt `recompute_layer` flag in `FinetunedTabPFNClassifier`/`FinetunedTabPFNRegressor` to new `PerformanceOptions` interface. ([#917](https://github.com/PriorLabs/TabPFN/pull/917))
- Fix `save_tabpfn_model` not setting `architecture_name="tabpfn_v3"` for v3 configs and not persisting `inference_config_`, which broke resuming v3 finetuning from a saved checkpoint. ([#930](https://github.com/PriorLabs/TabPFN/pull/930))
- Reduce KV cache GPU memory in `fit_with_cache` by materialising only the kept KV head(s) at cache-build time. Output is unchanged. ([#933](https://github.com/PriorLabs/TabPFN/pull/933))
- Fix `RuntimeError: No available kernel` on v3 inference for GPUs where none of FlashAttention / EfficientAttention / CuDNN-Attention are eligible (e.g. Turing-class cards like the T4) by adding `SDPBackend.MATH` as a final fallback in `_SDPA_BACKENDS`. ([#947](https://github.com/PriorLabs/TabPFN/pull/947))


## [7.1.1] - 2026-04-09

### Added

- Add modular experiment logging for finetuning with `experiment_logger` parameter, including `WandbLogger` for W&B tracking and a `FinetuningLogger` protocol for custom integrations. ([#815](https://github.com/PriorLabs/TabPFN/pull/815))
- Add three-tier authentication flow: browser-based login for graphical environments, headless interactive login with clipboard copy for SSH/cluster sessions, and clear step-by-step instructions for fully non-interactive environments. ([#862](https://github.com/PriorLabs/TabPFN/pull/862))

### Changed

- - Optimize regressor predict method for memory efficiency
    - Average ensemble outputs on-the-fly instead of accumulating all outputs
    - Reduces memory usage by avoiding storage of all intermediate outputs, especially beneficial for large `n_estimators` ([#745](https://github.com/PriorLabs/TabPFN/pull/745))

### Fixed

- Fix bugs where fit_mode="fit_with_cache" produced slightly incorrect predictions in v2.5 (but not v2): thinking tokens were added twice, `inference_precision` flag was not applied correctly. ([#852](https://github.com/PriorLabs/TabPFN/pull/852))


## [7.1.0] - 2026-04-02

### Added

- More informative Out-Of-Memory error message. ([#805](https://github.com/PriorLabs/TabPFN/pull/805))
- Add multi-GPU DDP support for finetuning via torchrun (auto-detected, no code changes needed) ([#812](https://github.com/PriorLabs/TabPFN/pull/812))
- Add task_type to forward. ([#844](https://github.com/PriorLabs/TabPFN/pull/844))
- Exclude very recent package release in environment ([#847](https://github.com/PriorLabs/TabPFN/pull/847))

### Changed

- Switch from Hugging Face to Prior Labs website for model license acceptance ([#798](https://github.com/PriorLabs/TabPFN/pull/798))
- "auto" device selection now uses all available CUDA GPUs instead of only the first one ([#808](https://github.com/PriorLabs/TabPFN/pull/808))
- Optimize fingerprint hashing in preprocessing: round feature matrix once instead of per-row, avoid redundant SHA-256 calls. Speeds up fit by up to 2x for large datasets. ([#818](https://github.com/PriorLabs/TabPFN/pull/818))

### Fixed

- Fix the pdf() in FullSupportBarDistribution to actually compute the probability density. ([#799](https://github.com/PriorLabs/TabPFN/pull/799))
- Fix float overflow in Yeo-Johnson inverse transform that produced `inf` values and silently degraded regression border resolution. ([#838](https://github.com/PriorLabs/TabPFN/pull/838))
- Fix differentiable input for v2.6 ([#843](https://github.com/PriorLabs/TabPFN/pull/843))


## [7.0.1] - 2026-03-26

### Added

- Remove the n_out parameter from get_architecture. ([#839](https://github.com/PriorLabs/TabPFN/pull/839))

### Changed

- Make TabPFN-2.6 the default model ([#840](https://github.com/PriorLabs/TabPFN/pull/840))


## [7.0.0] - 2026-03-24

### Added

- Introduce TabPFN-2.6 model and use as default ([#831](https://github.com/PriorLabs/TabPFN/pull/831))
- Added argument `use_fixed_preprocessing_seed` to `FinetunedTabPFNClassifier` and `FinetunedTabPFNRegressor` for improved finetuning performance.
- This PR changes the random seeds used in the preprocessing, which may cause slight differences in final outcomes compared to previous versions.
  ([#771](https://github.com/PriorLabs/TabPFN/pull/771))
- More informative Out-Of-Memory error message. ([#805](https://github.com/PriorLabs/TabPFN/pull/805))
- Added `max_onehot_cardinality` option to cap one-hot encoding expansion for high-cardinality categorical features. ([#833](https://github.com/PriorLabs/TabPFN/pull/833))

### Changed

- Introduces TabPFN-2.6 as the new default model for TabPFNClassifier and TabPFNRegressor ([#831](https://github.com/PriorLabs/TabPFN/pull/831))
- Remove unused functions `default_classifier_preprocessor_configs()` and `default_regressor_preprocessor_configs()` ([#831](https://github.com/PriorLabs/TabPFN/pull/831))
- "auto" device selection now uses all available CUDA GPUs instead of only the first one ([#808](https://github.com/PriorLabs/TabPFN/pull/808))
- Optimize fingerprint hashing in preprocessing: round feature matrix once instead of per-row, avoid redundant SHA-256 calls. Speeds up fit by up to 2x for large datasets. ([#818](https://github.com/PriorLabs/TabPFN/pull/818))
- Bump minimum torch version from 2.1 to 2.5 ([#823](https://github.com/PriorLabs/TabPFN/pull/823))
- Cache loaded checkpoints across fit calls: skip redundant disk I/O when the same model is loaded repeatedly (e.g. cross-validation, hyperparameter search). ([#832](https://github.com/PriorLabs/TabPFN/pull/832))

### Fixed

- Fix the pdf() in FullSupportBarDistribution to actually compute the probability density. ([#799](https://github.com/PriorLabs/TabPFN/pull/799))


## [6.4.1] - 2026-02-19

### Changed

- Download lock is now scoped to the target file path, allowing concurrent downloads of different model files to proceed in parallel instead of serializing all downloads behind a single global lock. ([#790](https://github.com/PriorLabs/TabPFN/pull/790))


## [6.4.0] - 2026-02-18

### Added

- Introduces dedicated method for fitting with differentiable input called `fit_with_differentiable_input()` ([#752](https://github.com/PriorLabs/TabPFN/pull/752))
- Pass through kwargs in FinetunedTabPFNClassifier and FinetunedTabPFNRegressor predict and predict_proba methods to allow additional options like output_type='full' ([#772](https://github.com/PriorLabs/TabPFN/pull/772))
- Add MPS memory limiting to prevent macOS system crashes when using Apple Silicon GPUs. Memory is automatically limited to 70% of recommended max on import. Configurable via `TABPFN_MPS_MEMORY_FRACTION` environment variable. ([#773](https://github.com/PriorLabs/TabPFN/pull/773))
- Added `TabPFNCUDAOutOfMemoryError` and `TabPFNMPSOutOfMemoryError` for GPU out-of-memory errors during prediction with large test sets, providing helpful guidance on batching predictions. ([#774](https://github.com/PriorLabs/TabPFN/pull/774))

### Changed

- Remove upper version limits on dependencies ([#764](https://github.com/PriorLabs/TabPFN/pull/764))
- Refactored preprocessing pipeline:
  * Introduced `FeatureSchema` system to track column metadata through transformations, replacing raw categorical index lists.
  * Added `PreprocessingPipeline` and `PreprocessingStep` interfaces for modular transformations and updated all preprocessing steps.
  * Added `TabPFNLabelEncoder` for centralized label validation and metadata extraction.

  ([#767](https://github.com/PriorLabs/TabPFN/pull/767))
- * Introduces AddSVDFeaturesStep as a dedicated preprocessing step for SVD feature generation
  * Removes SVD-related functionality from ReshapeFeatureDistributionsStep
  * Extracts utility functions to a new `tabpfn/preprocessing/steps/utils.py` module

  ([#768](https://github.com/PriorLabs/TabPFN/pull/768))
- SVD preprocessing is now applied after categorical encoding for more robustness. Note that this may result in slight variations in final outcomes compared to previous versions. ([#779](https://github.com/PriorLabs/TabPFN/pull/779))
- Remove `random_state` parameter from `AddFingerprintFeaturesStep`; fingerprint hashing is now fully deterministic and no longer uses a random salt. Predictions will differ slightly from previous versions due to the changed fingerprint values. ([#780](https://github.com/PriorLabs/TabPFN/pull/780))
- Fix bug related to column ordering in ordinal encoder by introducing `OrderPreservingColumnTransformer`. Note that this change can cause slight differences in final outcomes compared to previous versions. ([#788](https://github.com/PriorLabs/TabPFN/pull/788))

### Fixed

- Fix race condition when model is downloaded simultaneously by multiple processes ([#738](https://github.com/PriorLabs/TabPFN/pull/738))
- Fix infinite loop in fingerprint hashing when rows contain inf or very large floats ([#780](https://github.com/PriorLabs/TabPFN/pull/780))

### Deprecated

- Removes "scaler" as an option for `global_transformer_name` in `PreprocessorConfig` ([#768](https://github.com/PriorLabs/TabPFN/pull/768))


## [6.3.2] - 2026-01-30

### Added

- - Moved preprocessing-related code to dedicated modules inside `src/tabpfn/preprocessing/`
  - Renamed public functions: 
      - `validate_X_predict` → `ensure_compatible_predict_input_sklearn`
      - `validate_Xy_fit` → `ensure_compatible_fit_inputs_sklearn`

  ([#720](https://github.com/PriorLabs/TabPFN/pull/720))
- - Add new features to finetuning (metric selection, time limit, passing validation data)
    - Added `eval_metric` and `time_limit` parameters to `FinetunedTabPFNClassifier` and `FinetunedTabPFNRegressor` 
    - Added `X_val`, `y_val` parameters to `.fit()` of `FinetunedTabPFNClassifier` and `FinetunedTabPFNRegressor` 
  - Fix bug in finetuning for splitting very small datasets
  - Ensure finetuning compares to the default checkpoint and does not accept worse models after finetuning

  ([#730](https://github.com/PriorLabs/TabPFN/pull/730))
- - Ensure `TabPFNValidationError` wraps both custom and sklearn's validate_data() errors ([#732](https://github.com/PriorLabs/TabPFN/pull/732))
- Refactor of model encoder. Move imports from `tabpfn.architectures.base.encoders` to `tabpfn.architectures.encoders` ([#733](https://github.com/PriorLabs/TabPFN/pull/733))
- Renamed the estimator's `preprocessor_` attribute to `ordinal_encoder_` ([#756](https://github.com/PriorLabs/TabPFN/pull/756))
- Pass through kwargs in `FinetunedTabPFNClassifier` and `FinetunedTabPFNRegressor` predict and predict_proba methods to allow additional options like `output_type='full'` ([#772](https://github.com/PriorLabs/TabPFN/pull/772)) 


## [6.3.1] - 2026-01-14

### Added

- Ensure `TabPFNValidationError` wraps both custom and sklearn's validate_data() errors

## [6.3.0] - 2026-01-06

### Added

- Fix sklearn issue making new tests fail by @noahho in https://github.com/PriorLabs/TabPFN/pull/698
- Fix KDI transformer init signature for sklearn compatibility by @noahho in https://github.com/PriorLabs/TabPFN/pull/696
- Improved analytics for tracking usage of different fit modes by @safaricd in https://github.com/PriorLabs/TabPFN/pull/646
- Add finetuning wrapper for classifier by @bejaeger in https://github.com/PriorLabs/TabPFN/pull/701
- Add Enterprise Edition section to README by @noahho in https://github.com/PriorLabs/TabPFN/pull/704
- [WIP] Refactor preprocessing into preprocessors package by @noahho in https://github.com/PriorLabs/TabPFN/pull/697
- Make fitted attributes safe by @noahho in https://github.com/PriorLabs/TabPFN/pull/707
- Document available checkpoints on Hugging Face by @LeoGrin in https://github.com/PriorLabs/TabPFN/pull/690
- Custom error for input validation by @simo-prior in https://github.com/PriorLabs/TabPFN/pull/692

## [6.2.0] - 2025-12-18

### Added
- Add a `.to()` method to `TabPFNClassifier` and `TabPFNRegressor`, allowing the device to be changed after `.fit()` has been called. This change also stores the model on the GPU between `.fit()` and `.predict()` calls, use `.to("cpu")` to release this GPU memory. [#685](https://github.com/PriorLabs/TabPFN/pull/685)

### Changed

## [6.1.0] - 2025-12-15

### Added

- Allow `SUBSAMPLE_SAMPLES` in `InferenceConfig` to take a list of list of indices to subsample for each estimator [#622](https://github.com/PriorLabs/TabPFN/pull/622)

### Changed

- Don't select MPS devices below PyTorch 2.5 and raise an error if selected, due to poor performance [#619](https://github.com/PriorLabs/TabPFN/pull/619)
- In multi-GPU inference, cache the model(s) on each device between estimators, to improve speed [#628](https://github.com/PriorLabs/TabPFN/pull/628)
- Fix crash if model is loaded and then saved again [#672](https://github.com/PriorLabs/TabPFN/pull/672)

## [6.0.6] - 2025-11-10

### Added
- Add a link to the gated model docs to the error message [#613](https://github.com/PriorLabs/TabPFN/pull/613)
- Anonymously report on used `model_path` and `model_version` [#611](https://github.com/PriorLabs/TabPFN/pull/611)

## [6.0.1] - 2025-11-06

### Changed

- Updated automatic selection of memory saving mode to improve fit + predict speed [#605](https://github.com/PriorLabs/TabPFN/pull/605)

## [6.0.0] - 2025-11-06

### Added

- Released TabPFN-2.5, a strong improvement over TabPFNv2 scaling to datasets with up to 50,000 samples and 2,000 features (more details [here](https://priorlabs.ai/technical-reports/tabpfn-2-5-model-report)). This is used by default when using package version 6.0.0 and higher. To use the previous version, use `from tabpfn.constants import ModelVersion; TabPFNClassifier.create_default_for_version(ModelVersion.V2)`. Note that TabPFN-2.5 is released under a new [TABPFN-2.5 Non-Commercial License v1.0 license](https://huggingface.co/Prior-Labs/tabpfn_2_5/blob/main/LICENSE).

### Changed

- Deprecated the parameters `TabPFNClassifier(n_jobs=...)` and
  `TabPFNRegressor(n_jobs=...)` which had no effect, and replaced them with
  functioning `n_preprocessing_jobs`. We strongly recommend using the default value of
  `1`. [#555](https://github.com/PriorLabs/TabPFN/pull/555)
- Introduced interface to use `TabPFNClassifier` and `TabPFNRegressor` with multiple models in an ensemble. [#557](https://github.com/PriorLabs/TabPFN/pull/557)
- Fix precision of model outputs in the case when `softmax_temperature=1.0` [#569](https://github.com/PriorLabs/TabPFN/pull/569)
- Rename `tabpfn.config.ModelInterfaceConfig` to `tabpfn.inference_config.InferenceConfig` [#575](https://github.com/PriorLabs/TabPFN/pull/575)
- Add option to `TabPFNClassifier` to calibrate probabilities and tune decision thresholds for a specified metric. The feature can be used by specifying `eval_metric` and `tuning_config` during initialization [#218](https://github.com/PriorLabs/TabPFN-private/pull/218)
- Change `ensure_y_numeric=False` for `TabPFNRegressor` to `True` - need to validate `y_train` contains numerics.

## [2.2.1] - 2025-09-17

### Changed

- Fixed bug on multi-GPU systems leading to worse results

## [2.2.0] - 2025-09-15

### Added

### Changed

- Refactored preprocessing-related code [#503](https://github.com/PriorLabs/TabPFN/pull/503).
- Improved speed of `QuantileTransformer` for sample sizes larger 10k. This change also leads to subtle changes (improving the outcomes of the transformer slightly) at large sample sizes. [#503](https://github.com/PriorLabs/TabPFN/pull/503).
- @safaricd Clarified details of anonymous usage telemetry collection.

### Bug Fixes

## [2.1.4] - 2025-09-11 - **yanked**

### Added

### Changed

- @benraha Improved the inference speed on CPU significantly [#459](https://github.com/PriorLabs/TabPFN/pull/459).
- @benraha Added a fast-path for the column selection in RemoveEmptyFeaturesEncoderStep [#468](https://github.com/PriorLabs/TabPFN/pull/468).
- @safaricd Added anonymous usage analytics [#499](https://github.com/PriorLabs/TabPFN/pull/499)
- `TabPFNClassifier/Regressor.device_` has been replaced with `.devices_` [#496](https://github.com/PriorLabs/TabPFN/pull/496).

### Bug Fixes

## [2.1.3] - 2025-08-26

### Added

- Added several new finetuned model checkpoints. ([#462](https://github.com/PriorLabs/TabPFN/pull/462))

### Changed

### Bug Fixes

- Current infer categoricals crashes in case user tries to pass a feature as input that contains str and nan values. ([#432](https://github.com/PriorLabs/TabPFN/pull/432))
- Fixed a validation error that occurred when a `.env` file contained settings from other applications. ([#446](https://github.com/PriorLabs/TabPFN/pull/446))
- Fixed a crash on PyTorch versions older than 2.5 by correctly detecting Grouped-Query Attention (GQA) support. ([#438](https://github.com/PriorLabs/TabPFN/pull/438))

## [2.1.2] - 2025-08-03

- No changes -

## [2.1.1] - 2025-08-03

### Added

- Added a new `predict_logits()` method to `TabPFNClassifier` to return raw model outputs (logits). This is useful for model explainability tasks (e.g., with SHAP) that benefit from unnormalized, additive outputs.
- Support for MPS device: TabPFN can run on local Apple MPS Accelerator.

### Changed

- Increased the default value of the `n_estimators` parameter in `TabPFNClassifier` from `4` to `8`. This change aims to improve average accuracy by default, with the trade-off of increased inference time and memory usage. ([#384](https://github.com/PriorLabs/TabPFN/pull/384))
- Refactored the internal prediction logic for `TabPFNClassifier` for improved clarity, modularity, and maintainability.
- Regression finetuning outputs are renamed to more clearly reflect their purpose.
- Updated the Colab Notebook to include more of TabPFNs functionality (Row embeddings, string input data, missing value imputation, time series forecasting).
- Classifier finetunging now operates on the logits directly.

### Bug fix

- @benraha fixed a bug with differentiable inputs to the TabPFNClassifer.
- @zhengaq fixed a bug when a row was completely consisting of missing values.
- @rosenyu304 fixed a bug with the random number generator for old sklearn versions.

## [2.1.0] - 2025-07-04

### Changed

- **New Default Model**: The default classifier model has been updated to a new finetuned version (`tabpfn-v2-classifier-finetuned-zk73skhh.ckpt`) to improve out-of-the-box performance.
- **Overhauled Examples**: The finetuning examples (`finetune_classifier.py`, `finetune_regressor.py`) have been completely rewritten with a clearer structure, centralized configuration, and more robust evaluation.
- Simplified `ignore_pretraining_limits` behavior by removing redundant warnings when the flag is enabled.

### Fixed

- The model now automatically switches between `fit_mode='batched'` and standard modes when calling `fit()` and `fit_from_preprocessed()`. This prevents crashes and provides a smoother finetuning experience by logging a warning instead of raising an error.
