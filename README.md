# Real-Time Machine Learning Pipeline for Groundwater Dissolved Oxygen Prediction

This repository contains the codebase and research for a **Real-Time Machine Learning (RTML) pipeline** designed to predict and forecast dissolved oxygen (DO) concentrations in groundwater.

Dissolved oxygen is a critical water-quality indicator. Traditional measurements require labor-intensive field sampling. This system automates DO estimations by integrating multi-site historical data from the Water Quality Portal (WQP), real-time sensor streams, and satellite-derived meteorological data (NASA POWER).

## Key Features

- **Dual-Model Architecture**:
  - **Nowcast Predictor**: Leverages contemporaneously measured chemistry (e.g., pH, Temperature) and weather to estimate DO at the exact moment of sampling.
  - **Forecast Model**: Predicts DO using only lagged chemistry and real-time weather features, capable of predicting states before laboratory tests have concluded.
- **Robust Pipeline**: Includes comprehensive automated data ingestion, unit standardization, and the Garcia–Gordon (Weiss) equation for DO saturation conversion.
- **Cloud-Native Deployment**: Hosted on Google Cloud Platform, leveraging BigQuery, Firestore, Cloud Functions, and Vertex AI endpoints.
- **Temporal & Scalable Learning**: Built on XGBoost architectures, naturally handling irregularly missing real-world sensor data while optimizing over temporal (seasonality/lags) and meteorological indicators.

## Repository Structure

- `notebooks/`: Jupyter Notebooks used for research, model building, and pipeline prototyping.
- `docs/`: Extensive project documentation, methodology notes, and historical READMEs. Start with `Methodology.md` for a deeper pipeline layout. 
- `models/`: Serialized ML model artifacts (e.g., XGBoost `.pkl` files and `catboost_info` logs).
- `data/`: Filtered CSVs and datasets. 
- `assets/`: Output visualizations, model run results, and charting outputs.
- `archive/`: Previous experimental code, cleanup scripts, and old tests.
- `Deployment/`: Operational code mapping to different GCP/Cloud endpoints.

## Implementation Workflow
To understand the data extraction and predictive variables deeper, refer entirely to `docs/Methodology.md`, which outlines the precise data partitioning strategies, spatial-holdout testing methods, and GCP infrastructural schema.
