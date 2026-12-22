# neural-vol-calibrator

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green?style=flat-square)

Neural network calibration engine for **Heston & SABR** stochastic volatility models.  
The project investigates whether neural inference can reduce calibration latency relative to classical Levenberg-Marquardt optimization while maintaining acceptable parameter-recovery accuracy.

---

## Motivation

Calibrating stochastic volatility models to market option prices is a core task in quantitative finance. Classical methods (scipy, QuantLib) solve a non-linear least squares problem at each calibration — taking 2–5 seconds per surface. This project trains a neural network to learn the surface-to-parameter mapping directly, with the aim of much faster inference. Measured speed and accuracy results are not yet published in this repository.

---

## What is implemented

- Project setup
- Heston Monte Carlo pricer & parameter sampler
- SABR Monte Carlo pricer & parameter sampler
- Implied volatility surface builder
- Neural calibrator (PyTorch feedforward network)
- Classical benchmark (Scipy Levenberg-Marquardt)
- Evaluation: RMSE/MAE per parameter
- 3D Plotly vol surface visualizations (true vs predicted)
- Speed benchmark: neural vs classical
- Jupyter notebook demo

---

## Project Structure

```
neural-vol-calibrator/
├── data/               # Surface generation scripts
│   ├── heston.py       # Heston MC pricer & sampler
│   ├── sabr.py         # SABR MC pricer & sampler
│   └── surfaces.py     # Implied vol surface builder
├── models/             # Neural network architecture
│   ├── network.py      # Feedforward calibrator
│   └── train.py        # Training loop
├── calibration/        # Classical benchmark
│   └── lm_optimizer.py # Levenberg-Marquardt baseline
├── evaluation/         # Metrics & visualizations
│   └── metrics.py      # RMSE, MAE per parameter
├── notebooks/          # Demo Jupyter notebooks
├── requirements.txt
└── README.md
```

---

## Run it

```bash
pip install -r requirements.txt
python -m data.generate_data --model heston --n-surfaces 1000   # small trial run
python -m models.train --model heston
```

Then open `notebooks/demo.ipynb`. The default of 50,000 surfaces can take hours to generate.

---

## Stack

| Component | Library |
|---|---|
| Monte Carlo pricing | Python, NumPy |
| Neural calibrator | PyTorch |
| Classical baseline | SciPy |
| Visualization | Plotly |
| Notebooks | Jupyter |

---

## Author

**Abdellah Kahlaoui** — Master of Applied Mathematics, FST Settat  
[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=flat-square&logo=linkedin&logoColor=white)](https://linkedin.com/in/kahabdu1808)
[![GitHub](https://img.shields.io/badge/GitHub-AbdellahKah-181717?style=flat-square&logo=github)](https://github.com/AbdellahKah)

---

## License

MIT License — see [LICENSE](LICENSE) for details.

## Benchmark methodology

Performance comparisons should report:

- Hardware and software environment.
- Calibration dataset and sample size.
- Parameter-wise RMSE and MAE.
- Classical optimization convergence criteria.
- Neural inference latency.
- End-to-end calibration latency.

Quantitative speedup claims remain provisional until supported by reproducible benchmark results.
