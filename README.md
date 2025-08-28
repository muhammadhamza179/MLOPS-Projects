### MLflow Experiments and Model Registry

[![Python](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![MLflow](https://img.shields.io/badge/MLflow-2.0+-orange.svg)](https://mlflow.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

This repository contains MLflow tracking runs, artifacts, and example notebooks for classic ML and deep learning workflows. It demonstrates experiment tracking, metrics logging, model artifact storage, and model registration.

## Getting started

- **Prerequisites**:
  - Python 3.9+
  - pip
  - (Optional) conda or venv

- **Dependencies in this repo** (from `requirements.txt`):
  - mlflow
  - scikit-learn
  - pandas
  - numpy
  - keras
  - tensorflow (CPU by default; use `tensorflow` or `tensorflow-gpu` as appropriate)
  - hyperopt

- **Set up environment**

```bash
python -m venv .venv
. .venv/Scripts/activate   # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -c "import mlflow, sklearn, pandas, numpy, tensorflow, keras, hyperopt; print('OK')"
```

- **Open notebooks**
  - Launch Jupyter and open any of the notebooks:
    - `get-started.ipynb`
    - `1-MLproject/gettingstarted.ipynb`
    - `1-MLproject/housepricepredict.ipynb`
    - `2-DLMLFLOW/starter.ipynb`

```bash
jupyter notebook
```

## Tracking and UI

- MLflow will log runs under the `mlruns/` folders in each sub-project directory.
- To explore runs locally, start the MLflow UI from the project root:

```bash
mlflow ui --backend-store-uri . --host 127.0.0.1 --port 5000
```

Then open `http://127.0.0.1:5000` in your browser.

## Project layout

- `1-MLproject/`
  - `gettingstarted.ipynb`, `housepricepredict.ipynb`: classic ML examples (e.g., RandomForest) with hyperparameters and MSE logging.
  - `mlruns/`: experiment runs and model registry entries for this subproject.
  - `mlartifacts/`: serialized models and environment files produced by MLflow.

- `2-DLMLFLOW/`
  - `starter.ipynb`: deep learning example (Keras) with RMSE logging.
  - `mlruns/`: experiment runs and registered model versions (e.g., `wine-quality`, `finalmodel`).

- `get-started.ipynb`: quick-start notebook at the repository root.

- `requirements.txt`: dependencies for running notebooks and MLflow UI.

## Reproducing experiments

1. Activate your environment and install dependencies.
2. Open a notebook (e.g., `1-MLproject/housepricepredict.ipynb`).
3. Run all cells. MLflow logs will appear under the corresponding `mlruns/` directory:
   - Metrics: `metrics/`
   - Parameters: `params/`
   - Artifacts: `artifacts/`

### Reproduce: Classic ML (House Price)

- Open: `1-MLproject/housepricepredict.ipynb`
- Parameters logged (under `params/`):
  - `best_n_estimators`
  - `best_max_depth`
  - `best_min_samples_split`
  - `best_min_samples_leaf`
- Metric logged: `mse` (under `metrics/mse`)
- Artifact: trained model at `artifacts/model/` with `MLmodel`, `model.pkl`, and environment files.
- After running all cells:
  - Start UI: `mlflow ui --backend-store-uri 1-MLproject --host 127.0.0.1 --port 5001`
  - Open: `http://127.0.0.1:5001`
  - Compare runs by `mse` and params, and view the saved model.

### Reproduce: Deep Learning (Keras Starter)

- Open: `2-DLMLFLOW/starter.ipynb`
- Parameters logged (under `params/`):
  - `lr`
  - `momentum`
- Metric logged: `eval_rmse` (under `metrics/eval_rmse`)
- Artifact: Keras SavedModel under `artifacts/model/data/` (e.g., `model.keras`), plus `MLmodel` and env files.
- Parent/child runs: some runs are nested; use the UI to expand parent runs.
- After running all cells:
  - Start UI: `mlflow ui --backend-store-uri 2-DLMLFLOW --host 127.0.0.1 --port 5002`
  - Open: `http://127.0.0.1:5002`
  - Compare runs by `eval_rmse` and params, and inspect the saved model.

## Registering and loading models (generic)

- Register a model from a run (via UI or code). Programmatic example:

```python
import mlflow

run_id = "<RUN_ID>"              # e.g., from mlflow.last_active_run or UI
registered_name = "<MODEL_NAME>"  # choose a name meaningful to you

model_uri = f"runs:/{run_id}/model"  # default artifact path 'model'
mlflow.register_model(model_uri, registered_name)
```

- Load a model for inference (works across frameworks via PyFunc):

```python
import pandas as pd
import mlflow.pyfunc as pyfunc

# Option A: load a specific registered version
model = pyfunc.load_model("models:/<MODEL_NAME>/<VERSION>")

# Option B: load from a run directly
# model = pyfunc.load_model("runs:/<RUN_ID>/model")

sample = pd.DataFrame([{ "feature_1": 0.1, "feature_2": 1.2 }])
preds = model.predict(sample)
print(preds)
```

## Tips

- Keep your environments reproducible. MLflow persists `conda.yaml`/`python_env.yaml` and `requirements.txt` alongside models.
- Use meaningful run names and tags (e.g., dataset version, seed, and experiment purpose).
- Avoid hard-coding paths; prefer relative paths within notebooks for portability.

## Troubleshooting

- If the UI does not show runs, ensure you start `mlflow ui` from the same directory tree that contains `mlruns/`.
- On Windows PowerShell, activate venv with: `./.venv/Scripts/Activate.ps1`.
- If using GPU, ensure proper CUDA/cuDNN setup before installing a GPU-enabled TensorFlow build.

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Built with [MLflow](https://mlflow.org/) for experiment tracking and model management
- Examples use [scikit-learn](https://scikit-learn.org/), [TensorFlow](https://tensorflow.org/), and [Keras](https://keras.io/)

---

**Note**: This repository contains example MLflow experiments and is intended for learning and demonstration purposes.


