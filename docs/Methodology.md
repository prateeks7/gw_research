# Methodology

## A Real-Time Machine Learning Pipeline for Groundwater Dissolved Oxygen Prediction and Forecasting

---

## 1. Overview

This study develops and deploys a Real-Time Machine Learning (RTML) pipeline for predicting and forecasting dissolved oxygen (DO) concentrations in groundwater. DO is a critical water-quality indicator whose depletion signals contamination, biological activity, or geochemical stress; yet its measurement in groundwater requires labor-intensive field sampling. The proposed system automates continuous DO estimation by integrating multi-site historical water-quality archives, real-time sensor streams, and satellite-derived meteorological data within a scalable, cloud-native architecture. Two distinct model configurations are implemented: a **nowcast predictor** that leverages contemporaneously measured co-variates (water chemistry and weather) to estimate DO at the moment of sampling, and a **pure forecast model** that deliberately withholds all same-day in-situ analytes, relying exclusively on lagged observations and weather-driven signals to generate predictions ahead of field measurement. Both configurations are grounded in identical preprocessing and feature-engineering logic, enabling a direct, controlled comparison of their predictive power and their respective utility in operational scenarios.

The end-to-end pipeline spans five tiers: (i) raw data ingestion and multi-modal storage, (ii) data preprocessing and quality control, (iii) feature engineering, (iv) model training and evaluation, and (v) cloud deployment with automated continuous retraining. The following sections describe each tier in full methodological detail.

---

## 2. Data Sources

### 2.1 Historical Water-Quality Archive

The primary training corpus is derived from the United States Water Quality Portal (WQP), a federated repository aggregating sampling records from federal, state, tribal, and local monitoring programs. The raw archive (`resultphyschem.csv`) spans multiple decades and encompasses approximately 5.1 million records across 73,500+ unique monitoring locations, covering the continental United States and territories. The original schema contains more than 70 fields describing site identifiers, collection dates, analyte names, measured values, units, detection limits, quality flags, and spatial coordinates. From this archive, the following subset of analytes is retained as model inputs or target variables:

| Role | Analyte | Canonical Label |
|------|---------|-----------------|
| Target | Dissolved Oxygen | DO |
| Predictor | Temperature, water | Water_Temp |
| Predictor | pH | pH |
| Predictor | Specific conductance | Conductivity |
| Predictor | Total dissolved solids | TDS |
| Predictor | Nitrate | Nitrate |
| Predictor | Phosphorus | Phosphorus |
| Predictor | Ammonia and ammonium | Ammonia |

All other analytes are excluded to constrain the feature space to physically and chemically meaningful co-variates that co-vary with DO through well-established hydrogeochemical mechanisms.

### 2.2 Live Sensor Stream

In the operational deployment, water-quality measurements are submitted in real time by field personnel via a mobile application and by automated sensors. Each message carries the monitoring location identifier, collection date, analyte name, measured value, unit code, and geographic coordinates (latitude, longitude). Messages transit a Google Cloud Pub/Sub topic (`gw-ingest`) and are consumed by a serverless ingestion function. The same WQP analyte vocabulary is adopted for live records to maintain parity with the historical archive.

### 2.3 Meteorological Enrichment (NASA POWER API)

Surface meteorological conditions exert documented controls on groundwater DO through recharge dynamics, temperature-driven solubility, and biological oxygen demand. To capture these drivers, daily gridded climate data are sourced from the NASA Prediction of Worldwide Energy Resources (POWER) Application Programming Interface. Five parameters are retrieved at each site's geographic centroid for each prediction date:

| Symbol | Description | Unit |
|--------|-------------|------|
| T2M | Air temperature at 2 m | °C |
| RH2M | Relative humidity at 2 m | % |
| WS10M | Wind speed at 10 m | m s⁻¹ |
| PRECTOTCORR | Bias-corrected precipitation | mm day⁻¹ |
| ALLSKY_SFC_SW_DWN | All-sky downwelling shortwave radiation | MJ m⁻² day⁻¹ |

To minimize redundant API calls, all retrieved values are persisted in a BigQuery cache table (`gw_rtml.nasa_power_cache`) keyed on rounded coordinates and date. Subsequent requests for the same site-date pair are served from cache. NASA fill values (−999.0) are treated as missing and set to NaN before any downstream computation.

---

## 3. Data Storage Architecture

The system operates a dual-store strategy that balances query latency against analytical throughput.

**BigQuery** (analytical store): Three tables are maintained to deliberately separate concerns and optimize retraining costs. The baseline dataset, `gw_rtml.history`, contains the full WQP archive (~5.1 million rows) with the original 70-column schema uploaded entirely as strings to prevent data loss. The operational dataset, `gw_rtml.raw_measurements`, manages all live sensor records received since deployment using a streamlined schema (7 critical fields with strict numeric typing). This separation avoids schema conflicts and allows the Retrain Job to quickly query just the small `raw_measurements` table to check if a "new data threshold" has been met, before executing the heavy `UNION` and retrain cycle. Lastly, `gw_rtml.predictions` stores model-generated DO estimates with associated confidence metadata. Bulk historical data is loaded via the BigQuery Storage Read API using the Apache Arrow columnar format, which reduces the full 5.1-million-row transfer to approximately 60 seconds—an order of magnitude faster than the JSON REST interface.

**Firestore** (operational store): Two collections support low-latency inference. The `daily_docs` collection stores a merged document per site-date, updated incrementally as new analyte readings arrive (merging allows partial updates without full document rewrites). The `lag_state` collection maintains a two-day sliding window of analyte values per site, enabling the scorer to retrieve lag features without executing an analytical query.

---

## 4. Data Preprocessing

All preprocessing is encapsulated in a shared `preprocess` module that is called identically by the offline training notebooks and the online retraining job, ensuring strict train/inference parity.

### 4.1 Analyte Filtering and Name Standardization

Raw WQP records use dozens of variant spellings and sub-characterizations for the same physical analyte (e.g., "Dissolved oxygen (DO)", "Dissolved oxygen saturation", "DO"). A canonical mapping dictionary resolves all recognized variants to a single internal label and drops all unrecognized analytes. Leading and trailing whitespace is stripped from all character fields before mapping to eliminate encoding artifacts common in federated repositories.

### 4.2 Date Parsing and Value Coercion

Activity start dates are parsed with `pd.to_datetime` using `errors='coerce'`; unparseable strings produce NaT and the affected rows are dropped. Result values are coerced to numeric with `errors='coerce'`; non-numeric strings such as censored values ("< 0.1", "BDL", "ND") become NaN and propagate as missing observations rather than being imputed, consistent with the model's native missing-value handling.

### 4.3 Unit Standardization

Heterogeneous units within each analyte are resolved to a single target unit before aggregation. The principal conversions are:

- **Water temperature**: Fahrenheit to Celsius via $T_C = (T_F - 32) \times 5/9$.
- **Nitrate**: Multiple spellings of "mg/l" normalized to a single canonical string.
- **Specific conductance**: µmho/cm converted to µS/cm (numerically equivalent; unit label harmonized).
- **DO**: Units are resolved into two categories—direct mass-concentration units (mg/L or mg/l, used as-is) and saturation-percentage units (% saturatn, converted via the temperature-dependent Weiss equation described below). Rows carrying unresolved or unsupported units are dropped rather than imputed.

### 4.4 Dissolved Oxygen Saturation Conversion

A non-trivial fraction of WQP DO records are reported as percent saturation rather than absolute concentration. To convert these without introducing systematic error, the Garcia–Gordon (Weiss) approximation is applied:

$$\text{DO}_{\text{sat,SL}} = 14.652 - 0.41022 \cdot T + 0.007991 \cdot T^2 - 0.000077774 \cdot T^3$$

where $T$ is in-situ water temperature in °C and $\text{DO}_{\text{sat,SL}}$ is the oxygen saturation concentration at sea-level pressure in mg L⁻¹. An elevation correction accounts for reduced barometric pressure:

$$\text{DO}_{\text{sat}} = \text{DO}_{\text{sat,SL}} \times \frac{P}{P_0}$$

where $P/P_0$ is the ratio of local to standard atmospheric pressure estimated from site elevation. The final concentration is then:

$$\text{DO}_{\text{mg/L}} = \frac{\text{saturation\%}}{100} \times \text{DO}_{\text{sat}}$$

This conversion requires concurrent water temperature; records reporting saturation percent without a temperature reading on the same site-date are excluded. Representative conversions validate the formula (80% at 20 °C → 7.22 mg L⁻¹; 100% at 10 °C → 11.27 mg L⁻¹), recovering thousands of otherwise unusable records.

### 4.5 Spatial–Temporal Aggregation

Preprocessed records are pivoted from long (one row per analyte measurement) to wide (one row per site-date) format. For site-dates with multiple readings of the same analyte (e.g., duplicate samples, replicate instruments), the arithmetic mean is taken as the representative daily value. The grouping key is the tuple (MonitoringLocationIdentifier, ActivityStartDate, Latitude, Longitude).

### 4.6 DO Range Filtering

Physically implausible DO values (< 0 or > 20 mg L⁻¹) are replaced with NaN. The 20 mg L⁻¹ ceiling corresponds to the theoretical maximum solubility of oxygen in very cold, freshwater at sea-level conditions; values exceeding this threshold indicate sensor malfunction, data entry errors, or supersaturation events that are hydrologically atypical. Approximately 1,516 outliers are identified and removed from the 296,549 valid DO observations in the historical corpus.

---

## 5. Feature Engineering

### 5.1 Temporal Features

Seven temporal encodings are derived from the collection date:

- **Year**: Calendar year (numeric, captures long-term trends).
- **Month**: Calendar month (1–12).
- **DayOfYear**: Julian day (1–366, captures intra-annual position).
- **Season**: Categorical season encoded as an integer: Winter (DJF) = 0, Spring (MAM) = 1, Summer (JJA) = 2, Autumn (SON) = 3.
- **Month_sin** and **Month_cos**: Cyclical sine–cosine encoding of month, $\sin(2\pi \cdot \text{Month} / 12)$ and $\cos(2\pi \cdot \text{Month} / 12)$, which eliminates the artificial discontinuity between December and January that would otherwise appear in a linear month feature.

### 5.2 Lagged Features

Temporal autocorrelation in groundwater chemistry is exploited through lag features. The pivoted data frame is sorted ascending by (MonitoringLocationIdentifier, ActivityStartDate) before applying group-wise `.shift()` operations, ensuring that lags respect both the site identity and temporal ordering:

```python
df = df.sort_values(['MonitoringLocationIdentifier', 'Date'])
for col in lag_targets:
    df[f'{col}_lag1'] = df.groupby('MonitoringLocationIdentifier')[col].shift(1)
    df[f'{col}_lag2'] = df.groupby('MonitoringLocationIdentifier')[col].shift(2)
```

Lag-1 and lag-2 values are generated for fifteen variables—the six in-situ water-quality analytes (DO, Water_Temp, pH, Conductivity, Nitrate, Phosphorus) and the five NASA POWER meteorological variables—yielding 30 lagged features in total. Importantly, because groundwater sites are often sampled irregularly (monthly or seasonally), lag-1 does not universally represent the previous calendar day; it represents the most recent prior observation at that site, which may be days or weeks earlier. The tree-based model architecture treats these as "last known state" features and handles their irregular temporal spacing implicitly. Empirical availability of lag features in the historical corpus is approximately 72% for lag-1 and 57% for lag-2, reflecting the heterogeneous sampling frequency across the WQP network.

### 5.3 Final Feature Set

The complete feature matrix used for the **Integrated (Nowcast) Model** contains 40 columns:

| Category | Features | Count |
|----------|----------|-------|
| Current analytes | Conductivity, Nitrate, Phosphorus, TDS, Water_Temp, pH | 6 |
| Current weather | T2M, RH2M, WS10M, PRECTOTCORR, ALLSKY_SFC_SW_DWN | 5 |
| Temporal | Year, Month, DayOfYear, Season, Month_sin, Month_cos | 6 |
| Lag-1 analytes | DO_lag1, Water_Temp_lag1, pH_lag1, Conductivity_lag1, Nitrate_lag1, Phosphorus_lag1 | 6 |
| Lag-2 analytes | DO_lag2, Water_Temp_lag2, pH_lag2, Conductivity_lag2, Nitrate_lag2, Phosphorus_lag2 | 6 |
| Lag-1 weather | T2M_lag1, RH2M_lag1, WS10M_lag1, PRECTOTCORR_lag1, ALLSKY_SFC_SW_DWN_lag1 | 5 |
| Lag-2 weather | T2M_lag2, RH2M_lag2, WS10M_lag2, PRECTOTCORR_lag2, ALLSKY_SFC_SW_DWN_lag2 | 5 |
| **Total** | | **39** |

The **Forecast Model** feature set excludes all six current in-situ analytes (Conductivity, Nitrate, Phosphorus, TDS, Water_Temp, pH), retaining only weather, temporal, and lagged variables (33 features). This exclusion reflects the operational scenario in which a field prediction is required before laboratory results are available. Note that lagged analyte values—which represent prior confirmed measurements—are retained in the forecast model, as these are by definition already known at prediction time.

No imputation is applied to either feature set. Missingness is propagated as NaN and handled natively by the gradient-boosting training algorithm (see §6.1).

---

## 6. Model Development

### 6.1 Algorithm Selection

XGBoost (eXtreme Gradient Boosting) is selected as the base learner for both model configurations. The algorithm is well-suited to the present problem for four reasons: (i) it natively handles missing feature values by learning an optimal default split direction at each tree node, eliminating the need for imputation and preventing information leakage through imputed values; (ii) it scales efficiently to the training corpus (~295,000 rows, 40 features) on CPU hardware; (iii) it provides feature importance scores and is compatible with SHAP-based interpretability analysis; and (iv) XGBoost-format models are directly served by Vertex AI's pre-built prediction container without custom serving code.

### 6.2 Hyperparameters

Both model configurations share the following hyperparameter configuration, determined through prior experimentation on a held-out validation fold:

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `objective` | `reg:squarederror` | Standard MSE regression objective |
| `max_depth` | 7 | Controls tree complexity; prevents overfitting to noisy sparse features |
| `learning_rate` | 0.05 | Conservative shrinkage to allow 500 estimators to contribute |
| `n_estimators` | 500 | Upper bound; early stopping governs actual number used |
| `subsample` | 0.8 | Row subsampling per tree; improves robustness |
| `colsample_bytree` | 0.8 | Feature subsampling per tree; reduces correlation among trees |
| `min_child_weight` | 3 | Minimum sum of instance weight in a leaf; prevents over-fitting to rare site conditions |
| `gamma` | 0.1 | Minimum loss reduction for a split; adds regularization |
| `tree_method` | `hist` | Histogram-based approximate splits; substantially faster on dense numeric data |
| `early_stopping_rounds` | 50 | Halts training when validation RMSE fails to improve for 50 consecutive rounds |

### 6.3 Data Partitioning Strategy

A three-level holdout scheme is employed to evaluate both in-distribution generalization (test set) and out-of-distribution spatial generalization (holdout set):

1. **Spatial Holdout (10% of sites)**: A random 10% of unique MonitoringLocationIdentifiers are set aside entirely before any train/test splitting. These sites are never seen during training and serve as a stringent test of the model's ability to generalize to unobserved geographic locations—simulating deployment at a new monitoring site. Rows belonging to holdout sites are withheld from all training and parameter selection procedures.

2. **Temporal/Random Test Set (20% of the remaining rows)**: After removing spatial holdout sites, 20% of the remaining rows are randomly assigned to a test set. Although groundwater records are irregular time series, the spatial stratification already provides the primary robustness check; within-site temporal splitting would reduce the lag feature availability for the split year. Random splitting is adopted consistent with prior WQP-based modeling studies.

3. **Training and Validation Split (80/12.5/87.5 nested split)**: The remaining 80% of non-holdout rows are split into a training set (87.5%) and a validation set (12.5%). The validation set is passed as `eval_set` to the XGBoost `.fit()` call and governs early stopping.

Resulting split sizes from the historical corpus:

| Partition | Rows | Fraction |
|-----------|------|----------|
| Train | 186,907 | 63.2% |
| Validation | 26,701 | 9.0% |
| Test | 53,403 | 18.1% |
| Spatial Holdout | 28,023 | 9.5% |
| **Total** | **295,034** | **100%** |

### 6.4 Training Procedure

Rows with missing DO target values are excluded from training (XGBoost requires observed targets). The feature matrix retains all 39/33 features including those with substantial missingness; the model learns to exploit available features and route missing observations through the learned default branches. Geographic metadata (Latitude, Longitude) are excluded from the feature matrix to prevent the model from memorizing site coordinates rather than learning transferable hydrogeochemical relationships.

Training is executed with verbose logging of per-round RMSE on both the training and validation sets. Early stopping terminates training when validation RMSE fails to improve for 50 consecutive boosting rounds, with the best round's weights restored. The final number of estimators used is logged alongside all evaluation metrics.

### 6.5 Evaluation Metrics

Three metrics are computed on each partition (train, validation, test, spatial holdout):

- **Root Mean Squared Error (RMSE)**: $\sqrt{\frac{1}{n}\sum(y_i - \hat{y}_i)^2}$, in mg L⁻¹. Penalizes large errors and serves as the primary optimization target.
- **Mean Absolute Error (MAE)**: $\frac{1}{n}\sum|y_i - \hat{y}_i|$, in mg L⁻¹. Provides a directly interpretable average prediction error in the original units.
- **Coefficient of Determination (R²)**: $1 - \frac{\sum(y_i - \hat{y}_i)^2}{\sum(y_i - \bar{y})^2}$, dimensionless. Quantifies the fraction of variance in DO explained by the model; values near 1.0 indicate near-perfect prediction.

---

## 7. Model Results

### 7.1 Integrated (Nowcast) Model

The integrated model, trained with all 39 features including contemporaneous water chemistry, achieves the following performance:

| Partition | RMSE (mg L⁻¹) | MAE (mg L⁻¹) | R² |
|-----------|---------------|--------------|-----|
| Train | 1.549 | 0.965 | 0.806 |
| Validation | 1.742 | 1.083 | 0.750 |
| Test | 1.746 | 1.079 | 0.754 |
| Spatial Holdout | 1.803 | 1.136 | 0.721 |

The near-identical test and validation metrics confirm the absence of overfitting. The modest degradation on the spatial holdout (ΔR² ≈ 0.03 relative to test) indicates satisfactory generalization to unseen monitoring locations, which is a prerequisite for deployment at newly instrumented sites.

### 7.2 Forecast Model

The forecast model, which excludes all same-day in-situ analytes, represents a more challenging prediction task. Its performance reflects the information value of lagged and meteorological variables alone:

| Partition | RMSE (mg L⁻¹) | MAE (mg L⁻¹) | R² |
|-----------|---------------|--------------|-----|
| Train | 1.774 | 1.128 | 0.742 |
| Validation | 1.951 | 1.240 | 0.689 |
| Test | 1.940 | 1.231 | 0.692 |
| Spatial Holdout | 1.947 | 1.257 | 0.705 |

Despite operating without any contemporaneous chemistry inputs, the forecast model retains R² > 0.69 across all partitions. The surprisingly strong spatial holdout performance (R² = 0.705 vs. test R² = 0.692) suggests that lagged analyte states and meteorological drivers capture generalizable hydrogeochemical dynamics rather than site-specific signatures. The RMSE differential between the two models (~0.20 mg L⁻¹) represents the marginal predictive value of same-day laboratory measurements.

---

## 8. Deployment: Real-Time Machine Learning (RTML) Pipeline

The trained integrated model is deployed within a cloud-native RTML pipeline hosted on Google Cloud Platform. The architecture comprises four functional tiers—ingestion, scoring, storage, and retraining—interconnected by managed messaging and scheduling services.

### 8.1 Ingestion Layer: Aggregator (Cloud Function)

The Aggregator is an event-driven Cloud Function subscribed to the Pub/Sub topic `gw-ingest`. Upon receiving a message, it performs the following sequence:

1. **Decode and Validate**: The Base64-encoded JSON payload is decoded and validated against a required field schema (MonitoringLocationIdentifier, ActivityStartDate, CharacteristicName, ResultMeasureValue, Latitude, Longitude). Malformed or incomplete messages are rejected with a logged error.

2. **Dual Write**: Valid records are written simultaneously to two stores: (a) BigQuery table `gw_rtml.raw_measurements` for permanent archival and future retraining, and (b) Firestore collection `daily_docs` using a merge operation on the document key `{site_id}_{date_str}`. The Firestore merge pattern accumulates multiple analyte readings arriving at different times into a single site-date document without overwriting previously received fields.

3. **Meteorological Enrichment**: The function queries the BigQuery NASA POWER cache for weather data matching the site's coordinates and measurement date. On a cache miss, it fetches fresh data from the NASA POWER API with exponential backoff retry (delays: 1 s, 2 s, 4 s) and inserts the result into the cache.

4. **Scoring Task Enqueue**: After confirming successful data storage, the function pushes a Cloud Task to the Scorer service, passing the site identifier and date as payload. This triggers near-real-time inference without blocking the ingestion path.

### 8.2 Scoring Layer: Scorer (Cloud Run)

The Scorer is a containerized Cloud Run service that constructs model-ready feature vectors and calls the Vertex AI inference endpoint. It is triggered either by Cloud Tasks (for near-real-time scoring after measurement ingestion) or by Cloud Scheduler (for a daily batch run over all sites with recent measurements). Its processing sequence is:

1. **Fetch Daily Document**: Retrieve the site-date document from Firestore `daily_docs`, containing all analyte values received for that site and date.

2. **Fetch Meteorological Data**: Query the BigQuery NASA POWER cache for the five weather parameters.

3. **Retrieve Lag State**: Fetch the two-day lag window from Firestore `lag_state` for the site, obtaining lag-1 and lag-2 values for all 11 lagged variables (6 analytes + 5 weather parameters).

4. **Construct Feature Vector**: Assemble the 39-column feature vector in the exact column order used during training. Column ordering is critical because XGBoost serializes trees using positional feature indices; any reordering would silently corrupt predictions. The canonical order is:

   ```
   [Conductivity, Nitrate, Phosphorus, TDS, Water_Temp, pH,
    T2M, RH2M, WS10M, PRECTOTCORR, ALLSKY_SFC_SW_DWN,
    Year, Month, DayOfYear, Season, Month_sin, Month_cos,
    DO_lag1, DO_lag2, Water_Temp_lag1, Water_Temp_lag2,
    pH_lag1, pH_lag2, Conductivity_lag1, Conductivity_lag2,
    Nitrate_lag1, Nitrate_lag2, Phosphorus_lag1, Phosphorus_lag2,
    T2M_lag1, T2M_lag2, RH2M_lag1, RH2M_lag2,
    WS10M_lag1, WS10M_lag2, PRECTOTCORR_lag1, PRECTOTCORR_lag2,
    ALLSKY_SFC_SW_DWN_lag1, ALLSKY_SFC_SW_DWN_lag2]
   ```

   Missing values are passed as NaN and handled natively by the serialized model.

5. **Vertex AI Inference**: The feature vector is sent as a JSON payload to the Vertex AI online prediction endpoint hosting the deployed XGBoost model in the pre-built `xgboost-cpu.1-7` serving container.

6. **Write Prediction**: The returned DO estimate, along with the site identifier, prediction date, and metadata, is written to BigQuery `gw_rtml.predictions`.

7. **Update Lag State**: The current day's analyte values are shifted into the `lag_state` document—the current day becomes day_minus_1, the former day_minus_1 becomes day_minus_2—maintaining the two-day sliding window for subsequent predictions.

### 8.3 Continuous Retraining: Retrain Job (Cloud Run Job)

To prevent model staleness as new measurement data accumulates, a Cloud Run Job executes a complete retrain cycle on a monthly schedule. The job logic is:

1. **New Data Check**: Query `gw_rtml.raw_measurements` to count rows received since the last registered model's training cutoff date. If fewer than 50 new rows are available (configurable threshold `NEW_DATA_THRESHOLD`), the job exits without retraining to avoid fitting on statistically insufficient increments.

2. **Data Assembly**: Load the full `gw_rtml.history` table (~5.1 million rows) using the BigQuery Storage Read API with Apache Arrow, and append all rows from `gw_rtml.raw_measurements`. The merged dataset is saved locally as a CSV file for preprocessing.

3. **Preprocessing and Training**: The shared `preprocess` and `features` modules (identical to those used in the research notebooks) are applied to the merged dataset, followed by `train.train_model()`. This produces an updated XGBoost model, evaluation metrics, and serialized artifacts.

4. **Model Registration**: Model artifacts are uploaded to a versioned path in Google Cloud Storage. A new model version is registered in Vertex AI Model Registry with display name `gw-do-predictor`, an RMSE-annotated label, and a status label of "pending." New models do not automatically replace the production endpoint; they await administrator review and approval before promotion, providing a human-in-the-loop governance checkpoint.

### 8.4 Monitoring and Visualization

Prediction outputs accumulated in BigQuery `gw_rtml.predictions` are visualized in a Grafana dashboard connected to BigQuery as a data source. The dashboard surfaces time-series DO predictions per site, spatial coverage maps, and model performance indicators. Alert rules can be configured to notify operations staff when predicted DO drops below critical thresholds (e.g., the 4 mg L⁻¹ hypoxia threshold for aquatic systems).

---

## 9. Train–Inference Parity Verification

A formal parity verification step is executed before deploying any retrained model. The parity report compares the outputs of the deployment code path against the research notebook code path on a shared reference dataset. Verified components include:

| Component | Test | Status |
|-----------|------|--------|
| Analyte Filtering | Reference vs. deployment analyte mapping | Verified |
| Unit Standardization | All conversion pathways | Verified |
| DO % Saturation Conversion | Weiss equation coefficients | Verified |
| Spatial–Temporal Aggregation | Group-mean pivot | Verified |
| Outlier Removal | 0–20 mg L⁻¹ range filter | Verified |
| Lag Generation | Sort order and shift semantics | Verified |
| Lag Semantics | Intra-day lag behavior | Verified |

Intra-day lag behavior warrants particular note: when multiple DO readings exist for the same site-date (e.g., a morning and afternoon sample), after pivoting they collapse to a single mean row per site-date; the sort-then-shift procedure is therefore applied at the site-date level, not at the sub-daily level. This behavior is consistent between training and inference.

---

## 10. Two-Configuration RTML Framework

The pipeline is designed to support two operational deployment modes corresponding to the two trained model configurations:

**Mode 1 — Nowcast / Integrated Prediction**: The Scorer assembles all available features, including any same-day analyte measurements already present in the `daily_docs` Firestore document. This mode is invoked when partial or complete in-situ chemistry is available (e.g., temperature and pH submitted from a field instrument before DO is measured) and produces the most accurate estimate (R² ≈ 0.754). It is particularly suited to quality-assurance workflows where an expected DO value can be compared against a subsequently measured value.

**Mode 2 — True Forecast**: The Scorer omits all current-day analyte features and constructs the feature vector from lagged states and weather only. This mode supports predictive water-management decisions—alerting field teams to potentially hypoxic conditions before sampling, or scheduling remediation activities—and achieves R² ≈ 0.692 with an average absolute error of ~1.23 mg L⁻¹. The forecast pipeline architecture mirrors Mode 1 exactly in its ingestion, storage, and retraining components; only the feature construction step and the deployed model artifact differ. Full deployment of Mode 2 is planned as the next development phase.

---

## 11. System Architecture Summary

```
┌─────────────────────────────────────────────────────────────┐
│                    INGESTION TIER                           │
│  Mobile Sensors / Field App                                 │
│          │                                                  │
│          ▼                                                  │
│  Pub/Sub (gw-ingest)  →  Aggregator (Cloud Function)       │
│                              │                              │
│              ┌───────────────┼────────────────┐            │
│              ▼               ▼                ▼            │
│         BigQuery          Firestore       NASA POWER        │
│     (raw_measurements)  (daily_docs,      API Cache         │
│                          lag_state)                         │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                    SCORING TIER                             │
│  Cloud Scheduler (daily) + Cloud Tasks (real-time)          │
│          │                                                  │
│          ▼                                                  │
│    Scorer (Cloud Run)                                       │
│    Feature Assembly → Vertex AI Endpoint (XGBoost)         │
│          │                                                  │
│          ▼                                                  │
│    BigQuery (predictions) → Grafana Dashboard               │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                   RETRAINING TIER                           │
│  Cloud Scheduler (monthly)                                  │
│          │                                                  │
│          ▼                                                  │
│  Retrain Job (Cloud Run)                                    │
│  History (BQ) + raw_measurements → Preprocess → Train       │
│          │                                                  │
│          ▼                                                  │
│  GCS Artifacts → Vertex AI Model Registry (pending)        │
│          │                                                  │
│          ▼  [Admin Approval]                                │
│  Vertex AI Endpoint (promoted to production)               │
└─────────────────────────────────────────────────────────────┘
```

---

## 12. Reproducibility and Implementation Notes

- All preprocessing and feature-engineering code is shared between the research notebooks and the deployment pipeline, enforced through a common Python module structure. No preprocessing logic exists solely in the notebooks or solely in the deployment code.
- Model artifacts are version-controlled in Vertex AI Model Registry with RMSE and status labels, allowing rollback to any prior version.
- The canonical feature column list is serialized to `artifacts/feature_columns.json` at training time and loaded by the Scorer at inference time, preventing column-order drift across retraining cycles.
- The NASA POWER cache eliminates duplicate API calls for the same site-date, reducing latency and protecting against API rate limits in high-throughput operational periods.
- Geographic coordinates (Latitude, Longitude) are explicitly excluded from both training feature matrices to ensure that model accuracy reflects learned hydrogeochemical relationships rather than spatial memorization, which would fail to generalize to new sites.

---

*This methodology describes the complete pipeline from raw WQP data ingestion through cloud-native real-time deployment. The forecast pipeline (Mode 2) shares all components through the retraining tier; its Scorer-side feature construction and model artifact deployment constitute the remaining implementation phase.*
