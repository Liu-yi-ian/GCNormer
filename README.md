# GCNormer

Official code for GCNormer, designed for node classification on heterophilic graphs.

## Environment Setup

Python 3.9+ is recommended.

1) Create and activate a conda environment

```bash
conda create -n gcnormer python=3.9 -y
conda activate gcnormer
```

2) Install dependencies

```bash
pip install -r requirements.txt
```

## Run Training

The training script is `GCNormer-code/train.py`. Run it from the `GCNormer-code` directory so relative paths resolve correctly.

```bash
cd GCNormer-code
python train.py --dataset dataset_name
```

Available datasets (matching `GCNormer-code/config/*.ini`):

- `squirrel`
- `chameleon`
- `cornell`
- `texas`
- `wisconsin`

After training, you will get:

- Metrics (Accuracy, Macro-F1)
- Structural analysis CSV: `results/<dataset>/struct_analysis_<dataset>.csv` (optional)

## Project Structure

```
GCNormer/
├─ GCNormer-code/                # Core code
│  ├─ train.py                   # Training entry point
│  ├─ models.py                  # GCNormer model
│  ├─ layers.py                  # GCN and Selfattention layers
│  ├─ utils.py                   # Data loading, graph build, metrics
│  ├─ config.py                  # .ini config reader
│  ├─ config/                    # Dataset configs
│  │  ├─ squirrel.ini
│  │  ├─ chameleon.ini
│  │  ├─ cornell.ini
│  │  ├─ texas.ini
│  │  └─ wisconsin.ini
│  └─ requirements.txt           # Code directory dependencies
├─ dataset/                      # Datasets
│  ├─ squirrel/
│  │  ├─ out1_node_feature_label.txt
│  │  └─ out1_graph_edges.txt
│  └─ ...                        # Other datasets follow the same structure
├─ results/                      # Training outputs and analysis results
```

### Dataset Files

Each dataset directory should contain:

- `out1_node_feature_label.txt`: node features and labels
- `out1_graph_edges.txt`: graph edge list

Key config fields (e.g., `GCNormer-code/config/squirrel.ini`):

- `data_set`: dataset name (must match the `dataset/` subfolder)
- `structgraph_path`: edge file path (relative to `GCNormer-code/`)
- `data_path`: dataset root path (relative to `GCNormer-code/`)

