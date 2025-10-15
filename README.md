# Multimodal-Approach-to-Heritage-Preservation-in-the-Context-of-Climate-Change


## Overview
This repository contains the implementation of a multimodal learning framework designed to predict material degradation from heterogeneous data sources (sensor readings, textual/image descriptors, and contextual features).  
The proposed method introduces an **Adaptive Barlow Twins loss** combined with **architectural simplicity** to achieve effective multimodal learning without large-scale pretraining.

## Key Contributions
1. **Adaptive Multimodal Loss**  
   A modified Barlow Twins objective encouraging partial correlation between modalities (target = 0.5), with a weighted decorrelation term and adaptive scheduling.

2. **Lightweight Multimodal Architectures**  
   Implementation of architectural simplification of PerceiverIO for small datasets.

3. **Comprehensive Benchmark**  
   Evaluation across multimodal and unimodal settings with ensemble validation and correlation sensitivity analysis.

## Repository Structure
<pre>
├── config.py # Global hyperparameters and device configuration
├── data_utils.py # Data preprocessing, padding, and augmentation
├── models.py # Model architectures and AdaptiveMultimodalLoss
├── training.py # Training loop and evaluation routines
├── reporting.py # Visualization and result reporting
├── main.py # Complete experimental pipeline
├── feature_extraction.py # Feature extraction and dataset creation
├── requirements.txt # Package dependencies
└── data/ # (Expected data directory)
</pre>



## Data
The experiments require two CSV files:
- `data/df_sensors.csv`  
- `data/df_images.csv`  

Each must contain a column `"ID"` for sample identification and a target column `"Aspect général"`.  
Samples with missing labels are automatically removed, and feature padding is applied to align modalities.

## Setup

## Environment
```bash
python -m venv .venv
source .venv/bin/activate      # Linux/Mac
.venv\Scripts\activate         # Windows

pip install -r requirements.txt

## Requirements

Main dependencies (see `requirements.txt` for exact versions):

- PyTorch  
- Transformers  
- NumPy / Pandas / Scikit-learn  
- Matplotlib / Seaborn  

Install with:

```
```bash
pip install -r requirements.txt
```
#Running the Experiment

Update the dataset paths in main.py if necessary:

```bash
sensor_path = "data/df_sensors.csv"
image_path  = "data/df_images.csv"
```
Then execute:
```bash
python main.py
```
