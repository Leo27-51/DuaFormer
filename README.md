# DuaFormer

DuaFormer forecasts multivariate time series with two independently parameterized projections of each channel's 96-step history. Their fused tokens interact through masked pyramidal attention along the variable axis.

The [paper runner](DuaFormer/paper.py) trains the **DuaFormer** column of the main benchmark using the selected configurations. The model is in [model/DuaFormer.py](DuaFormer/model/DuaFormer.py), pyramid attention is in [layers/PAM.py](DuaFormer/layers/PAM.py), and the original experiment registry is in [experiments/exp_basic.py](DuaFormer/experiments/exp_basic.py). The paper runner imports the model directly. The older `run.py` interface has different training defaults.

## Quick start

Run commands from the repository root. The training server used CPython 3.12.3 on Linux x86-64, PyTorch 2.8.0+cu128, CUDA 12.8, cuDNN 9.10.2.21 and TF32 on an RTX PRO 6000.

| Package | Version | Role |
| --- | --- | --- |
| torch | 2.8.0 | Training, prediction and readout fitting |
| numpy | 2.3.2 | Numeric arrays and seeding |
| pandas | 2.2.3 | Dataset loading |
| scikit-learn | 1.7.2 | Training-set standardization |
| matplotlib | 3.10.5 | Original runner's plotting utilities |
| einops | 0.8.1 | Retained attention utilities |

Choose one installation command in a clean Python 3.12 environment.

- Standard installation: `python -m pip install -r requirements.txt`. The [core requirements](DuaFormer/requirements.txt) work with an existing compatible PyTorch 2.8.0 build.
- Training server environment: `python -m pip install -r DuaFormer/requirements-cu128.txt`. This [GPU requirements file](DuaFormer/requirements-cu128.txt) includes the recorded Linux CPython 3.12 wheel with its SHA-256 digest and the scientific and CUDA dependency versions. Use a compatible NVIDIA driver.

The optional upstream Reformer layer requires `reformer-pytorch==1.4.4` from the original project configuration. DuaFormer does not use that layer. The embedding utility imports PyTorch interpolation directly.

```sh
python -m pip check
python DuaFormer/paper.py --smoke --output check
python -m unittest discover -s DuaFormer -p test_paper.py -v
```

The smoke test runs one optimizer step on synthetic data, selects a checkpoint, refits the output layer and evaluates it on CPU. Use a fresh output directory for each run. The tests check the registry, the shapes of all 20 forecasts, split boundaries and checkpoint reload.

## Data

See [data access](DuaFormer/readme.txt) for the original download information. Extract the five files beneath a common data root. [settings.json](DuaFormer/settings.json) records the SHA-256 hashes and hyperparameters. Preserve the original file contents, including line endings. The runner checks the hashes before training.

| Dataset argument | Relative path | Channels |
| --- | --- | ---: |
| ECL | electricity/electricity.csv | 321 |
| Exchange | exchange_rate/exchange_rate.csv | 8 |
| Traffic | traffic/traffic.csv | 862 |
| Weather | weather/weather.csv | 21 |
| Solar | Solar/solar_AL.txt | 137 |

## Train and evaluate

For one forecast task, replace `./data` with the directory containing the five subdirectories.

```sh
python DuaFormer/paper.py --data-root ./data --dataset Exchange --horizon 192 --seed 2021 --output runs/one
```

For all 60 training runs, use the following command. The Bash launcher accepts the same arguments as the Python entry point. A CUDA GPU is recommended, especially for Traffic.

```sh
bash DuaFormer/scripts/DuaFormer.sh --data-root ./data --all --output runs/full
```

On Windows, use `python DuaFormer/paper.py --data-root ./data --all --output runs/full`. Select a device with `--device cpu` or `--device cuda`. Each completed run writes a final state dictionary and a JSON record containing configuration, window counts, validation scores and test MSE/MAE. The full run also writes `summary.csv` with means and sample standard deviations across seeds 2021, 2022 and 2023 for each horizon (96, 192, 336, 720).

## Evaluation protocol

- Split each series chronologically into approximately 70% training, 10% validation and 20% test. Fit the scaler on training data. Targets stay within their split. Each window can use the preceding 96 observed steps.
- Select the checkpoint by validation MSE. Score all validation and test windows on the standardized scale. Solar omits per-window normalization. Weather uses AdamW and MSE plus 0.1 times MAE. The other datasets use Adam with MSE.
- Where the selected penalty is numeric, freeze the encoder and refit the final linear layer using all training windows. The penalty shrinks changes to the checkpoint weights and bias. A null penalty keeps the original checkpoint. The saved weights include any refit.
- This release uses the final selected parameters. The study screened configurations at horizon 96, seed 2021, then compared refinements by three-seed validation MSE. Earlier test results were known during tuning. Exact scores can vary with device, precision and software versions.

This release covers the main DuaFormer experiments. The historical search, earlier ablations, perturbation tests and other models' training pipelines are outside its scope.

## Acknowledgments

The project adapts the [iTransformer codebase](https://github.com/thuml/iTransformer) by Liu et al. and draws on [Pyraformer](https://github.com/ant-research/Pyraformer) by Liu et al. for pyramidal attention. DuaFormer changes the embedding and the interaction axis. The corresponding upstream license texts are included for [iTransformer](iTransformer.LICENSE) and [Pyraformer](Pyraformer.LICENSE).
