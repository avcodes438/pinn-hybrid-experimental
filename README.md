# Hybrid PINN with Experimental Data

> Reproducibility code for: *Hybrid PINNs with Experimental Data for Real-Time Hemodynamic Prediction and Clinical Decision Support* — International Journal of Medical and Pharmaceutical Research, December 2025.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Paper summary

Pure physics-informed networks rely on the assumption that the modeled equations capture every relevant phenomenon. In real arteries this is rarely true: vessel wall compliance, branch flow splits, and patient-specific viscosity all introduce model error. This paper presents a hybrid framework in which sparse experimental measurements (4D-flow MRI velocity samples and Doppler ultrasound peak velocities) are used as a soft data constraint alongside the Navier–Stokes residual.

The contribution is a principled weighting scheme between physics and data losses based on the local measurement uncertainty, allowing the network to defer to data where measurements are dense and to physics where they are sparse. We demonstrate sub-second inference on retrained models, supporting use as real-time clinical decision support during interventional procedures.

## What this repository contains

```
pinn-hybrid-experimental/
├── src/
│   ├── data_assimilation.py    # Uncertainty-weighted data loss
│   ├── measurement_loaders.py  # 4D-flow MRI and Doppler readers
│   └── realtime_inference.py   # Quantized inference for sub-second eval
├── configs/                    # Per-patient, per-modality configs
├── experiments/                # De-identified measurement bundles
├── notebooks/                  # Figure & table notebooks
├── scripts/                    # Train, evaluate, benchmark
└── data/                       # Pointers to Zenodo (gitignored)
```

## Method

The training loss extends the standard PINN loss with a measurement-fitting term:

```
L = λ_pde · L_NS  +  λ_bc · L_BC  +  Σ_k (1 / σ_k²) · ||u_θ(x_k) − ū_k||²
```

where `(x_k, ū_k, σ_k)` is the k-th measurement (location, value, standard deviation). The inverse-variance weighting matches the Bayesian interpretation of measurements as Gaussian observations of the true field, and removes the need to hand-tune a single global `λ_data`.

## Reproducing the results

```bash
git clone --recurse-submodules https://github.com/avcodes438/pinn-hybrid-experimental.git
cd pinn-hybrid-experimental
python -m venv .venv && source .venv/bin/activate
pip install -r vascupinn/requirements.txt
pip install -r requirements.txt

# Download de-identified measurement bundles
python scripts/download_data.py

# Train per-patient models
bash scripts/train_all_patients.sh

# Reproduce real-time inference benchmark
python scripts/benchmark_inference.py --device cuda
```

## Data availability

All measurements used in the paper are de-identified per IRB protocol and released on Zenodo. The download script in `scripts/download_data.py` retrieves the latest released bundle. Patient identifiers in the paper map to bundle IDs as documented in `data/PATIENT_MAPPING.md`.

## Citation

```bibtex
@article{vaghela2025hybrid,
  title   = {Hybrid PINNs with Experimental Data for Real-Time Hemodynamic Prediction and Clinical Decision Support},
  author  = {Vaghela, Aaryasinh},
  journal = {International Journal of Medical and Pharmaceutical Research},
  year    = {2025},
  month   = {12}
}
```

## License

MIT — see [LICENSE](LICENSE).

## Contact

Aaryasinh Vaghela — aaryasinh.vaghela@gmail.com
