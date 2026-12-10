---
title: KineTopus Engine
emoji: 🔭
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: 1.34.0
app_file: app.py
python_version: "3.10"
pinned: false
---

🌐 **English** | [Español](README.es.md)

# 🔭 Kinetopus Engine: Financial Computational Physics Engine

> **What is it?** It is a mathematical architecture that transforms the chaotic noise of time series into continuous physical laws, discovering the equation that dictates their inertia

[![Status: Research Preprint](https://img.shields.io/badge/Status-Research%20Preprint-blue)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7431018)
[![DOI](https://zenodo.org/badge/1242321109.svg)](https://doi.org/10.5281/zenodo.24166175)
[![SSRN Preprint](https://img.shields.io/badge/SSRN-Preprint%207431018-002D62.svg?logo=elsevier&logoColor=white)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7431018)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0008--9155--4653-A6CE39.svg?logo=orcid&logoColor=white)](https://orcid.org/0009-0008-9155-4653)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
[![Interactive Space](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Space-FFD21E)](https://huggingface.co/spaces/Juan778/KineTopus_Engine)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

📄 **Formal Scientific Paper:** Read the paper in [Kinetopus_Engine_Paper.pdf](Kinetopus_Engine_Paper.pdf) or on [SSRN (Preprint ID 7431018)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7431018).

---

## 🧭 Context and Problem to Overcome

When I entered the world of trading, in an attempt to make sense of what I was seeing in an intuitive and logical way, a question arose that became impossible to ignore: if you look at a price chart from the right scale, certain segments curiously resembled mathematical functions I had already seen in school—a parabola, an exponential decay, a damped oscillation... It was an association the eye recognized easily, yet the conventional financial world dismissed as an illusion or noise.

![alt text](docs/assets/image-1.png)

That sparked a question that proved impossible to ignore: **what if it wasn't an illusion?**

The problem was that turning that intuition into something tangible and rigorous was enormously difficult. Markets are noisy by nature, data arrives discrete and fragmented like candlesticks on a chart, and traditional statistical tools (linear regressions, ARIMA, neural networks) are designed to *describe* past behavior or *fit* patterns, not to *discover* the physical law generating it. They are black boxes that predict without explaining.

Added to this is a structural problem in the ecosystem: most advanced quantitative analysis solutions depend on cloud infrastructure, paid APIs, or high-performance hardware—a real barrier for any independent researcher wanting to experiment with total sovereignty over their data.

**Kinetopus was born as a personal experiment to validate this intuition.** The idea was to build, from scratch, a mathematical pipeline capable of seeing what the eye already suspected: that beneath the noise, financial markets—and other complex time series—obey dynamics governed by local differential equations. And once the infrastructure was built, it became clear that the same logic was applicable far beyond an asset's price: climate data, physiological signals, any dynamical system evolving over time.

> *It is not about predicting the future with certainty. It is about discovering the physics that is building it right now.*

---

## 🌌 Project Thesis

The seemingly discrete, noisy, and random data of financial markets (and other complex time series) hide an underlying mathematical behavior, structured as governing deterministic functions. That is, going from discrete temporal data to equations capable of approximating the future.

My purpose is to demonstrate and operationalize this thesis through the following steps:

1. **Discrete-to-Continuous Transition:** Transform the cloud of disconnected points into continuous, differentiable mathematical functions through topological smoothing.
2. **Physical Discovery:** Apply mathematical logic and chaos-physics algorithms to unravel the Ordinary Differential Equations (ODEs) governing the inertia of the data.
3. **Deterministic Validation:** Demonstrate that, observed at the right scale and under the right framework, the movements of some time series such as trading can follow demonstrable and short-term predictable mathematical logics.

---

## ⚙️ Mathematical Architecture (Transmutation Pipeline)

Below, I summarize the 3 main logical layers with which the engine's logic operates:

1. **Spectral Sensor (FFT):** Detects the 2 main periods (Top-K=2) to inform the stiffness of the subsequent shaping.
2. **Topological Shaper ($C^2$ Splines):** Transforms the cloud of disconnected points into a continuous, infinitely differentiable mathematical sheet, eliminating numerical noise. For this, I relied on the AAA algorithm.
3. **Physical Discovery:** Applies *Sparse Identification of Nonlinear Dynamics*, mathematical logic, and chaos-physics algorithms to unravel the Ordinary Differential Equations (ODEs) governing the inertia of the data. Because data can change its mathematical nature over time, cumulative errors (CUSUM) are measured to detect whether there is a regime or inertia shift and recalculate the new differential equation taking shape.

---

## 🧪 Validation Methodology

Building the core of the engine was only the first half of the problem. The second, perhaps more critical, was knowing whether it actually worked—and under what conditions.

### Step 1 · Parameter Optimization

The engine exposes several parameters that control system sensitivity: spline smoothing tolerance, CUSUM detector thresholds, SINDy polynomial complexity, among others. Some of these parameters have such a global impact that setting them manually with physical judgment was sufficient. Others, however, depend strongly on the asset and the time horizon analyzed.

For the latter, I designed a **composite score**—a scoring function weighting physical fit quality ($R^2$), purity of detected regimes, and coherence of the stochastic projection—and applied a search algorithm that maximizes that score automatically. The result: instead of "guessing" ideal parameters, the system *discovers* them for each case.

### Step 2 · Walk-Forward Validation

With parameters calibrated, the next challenge was validating *predictive* performance honestly, without contaminating the future with past information (a flaw known as **look-ahead bias**).

For that, I designed a **Walk-Forward Validation** protocol, the most rigorous standard in time-series model validation:

```
[─────── History ────────][─ Test ─]   → Iteration 1
         [─────── History ────────][─ Test ─]   → Iteration 2
                  [─────── History ────────][─ Test ─]   → Iteration N
```

In each iteration, the engine trains strictly on the past history block, discovers its physical equation, projects the next $N$ candles, and compares against the real future—which it never saw. The window advances and the process repeats. The final output is a **database** with hundreds of iterations per asset and per period-interval combination, serving as raw material for statistical analysis.

### Step 3 · Results Analysis

With the generated database, I applied an exploratory analysis (`notebooks_val/3_Analytics_and_Discovery.ipynb`) to separate noise from signal: identifying in which asset-and-timeframe combinations the engine demonstrates a **real statistical edge**, quantified via Hit Ratio (directional accuracy), Alpha against a statistical benchmark (ARIMA), and the model's mathematical mortality rate.

---

## 📊 Results and Demonstrations

---

> **Note:** The parameter optimization applied in these tests was based on empirical criteria designed to speed up experimentation. That is, the engine is not operating at its maximum predictive capacity; a more exhaustive calibration would likely improve these results. The goal here was to demonstrate that the system is capable of discovering latent mathematical relationships and projecting them coherently into the future.

Below, I share screenshots of manual tests run on **BTC-USD** as a visual verification:

![alt text](<docs/assets/Captura de pantalla 2026-04-21 215517.png>) ![alt text](<docs/assets/Captura de pantalla 2026-05-15 142259.png>)
![alt text](<docs/assets/Captura de pantalla 2026-04-21 230356.png>) ![alt text](<docs/assets/Captura de pantalla 2026-04-20 162859.png>)

#### Why BTC-USD?

Choosing Bitcoin as the primary test asset is not accidental. BTC-USD operates in a 24/7 market with no session interruptions, generating continuous time series with higher data density. Moreover, being an asset dominated by participants who trade using technical analysis, collective behavioral patterns tend to form more pronounced mathematical structures (supports, resistances, cycles), creating fertile ground for a physical discovery engine to find governing dynamics more clearly.

#### Interpretation: Kinetopus vs. the State of the Art

What the charts show is a remarkable correspondence between the engine's projection and observed reality, maintaining structural coherence across horizons of **50 to 100 candles**—a result worth putting into perspective against conventional approaches:

| Approach | Typical Useful Horizon | Main Limitation |
|---|---|---|
| **ARIMA / SARIMA** | ~3–5 steps before collapsing to the mean | Linear autoregressive model: the forecast quickly converges to a flat line (the historical mean). Unable to capture nonlinear dynamics. |
| **Machine Learning** (XGBoost, Random Forest) | ~5–15 steps (with intensive feature engineering) | Require manual feature engineering. Predict point-by-point without modeling the underlying dynamics. Prone to overfitting on noisy financial data. |
| **Deep Learning** (LSTM, Transformer) | ~10–30 steps (with massive datasets) | Opaque black boxes requiring huge data volumes and expensive hardware (GPUs). Capture temporal correlations, but do not discover the *physical law* generating the move. Highly sensitive to regime shifts. |
| **Kinetopus** | **~20–100+ candles** (depending on the regime) | White box: the discovered equation is legible and interpretable. Runs on a 16GB laptop without a GPU. Its natural limitation is regime shift—which CUSUM itself detects. |

The fundamental difference is not only quantitative (more candles), but **qualitative**: while statistical and ML models *fit curves* to the past hoping the pattern repeats, Kinetopus *discovers the differential equation* generating the movement and integrates it forward. It is the difference between memorizing the answer and understanding the physics of the problem.

---

## 🛠️ Installation and Usage

Kinetopus Engine is designed under the principle of **Total Sovereignty and Privacy (Local-First)**. All matrix and vector computation runs strictly on the user's hardware. It is optimized for resource-constrained environments (16GB RAM).

### Prerequisites
* Python 3.10 or higher.

### Environment Setup
```bash
# 1. Clone the repository
git clone https://github.com/JuanDie778/KineTopus-Engine.git
cd KineTopus-Engine

# 2. Install strict dependencies
pip install -r requirements.txt
```

### Launch the Workbench
The engine includes an interface built in **Streamlit** and **Plotly** acting as the Main Dashboard.

```bash
# On Windows (using the provided script)
./run_app.ps1

# Or directly via Streamlit
streamlit run app.py
```

---

## 🔬 Discoveries and Quant Lab

The repository includes a rigorous validation environment in the `notebooks_val/` folder. Some key findings from the latest analytical report (`3_Analytics_and_Discovery.ipynb`):

* **Mathematical Resilience (0% Mortality):** Across hundreds of *Walk-Forward* iterations over diverse timeframe and asset configurations (C, MSFT, SOL-USD, XLF), the engine demonstrated a 0.0% mathematical failure rate, proving the absolute stability of the SINDy extraction system.
* **Beating Chance (Hit Ratio > 53%):** In directional predictive simulations (Future Segment 1), the Physical Laws discovered by Kinetopus manage to identify **"exploitable niches"**, consistently surpassing the blind stochastic barrier (50%) and beating purely statistical models (such as ARIMA) in directional survival comparisons.

---

## 📚 Dive Deeper into the Architecture

If you want to understand the theoretical core, code topology, or design manifesto, we invite you to explore the `docs/` folder:

* 📜 [`PROJECT_MANIFESTO.md`](docs/PROJECT_MANIFESTO.md): Our *Local-First* philosophy and non-negotiable principles of mathematical privacy.
* 🧠 [`LOGICA_DEL_SISTEMA.md`](docs/LOGICA_DEL_SISTEMA.md) / [`SPEC_QUANT_ENGINE.md`](docs/SPEC_QUANT_ENGINE.md): The math stripped bare. How we turn market noise into pure stochastic equations.
* 🏗️ [`ARCHITECTURE.md`](docs/ARCHITECTURE.md): The structural design and flow of inertia through the 5 layers of the engine.

---

## 📄 License and Credits

### License

This project is distributed under the **[Apache License 2.0](LICENSE)**.

You are free to use, modify, and distribute this software, including for commercial purposes, provided that the copyright notice and attribution to the original author are retained. See [`LICENSE`](LICENSE) for full terms.

---

### Academic Credits

Kinetopus Engine was not born in a vacuum. It stands on the shoulders of researchers who formalized the mathematical tools that make it possible. To all of them, explicit acknowledgment:

| Algorithm / Concept | Role in the Engine | Reference |
|---|---|---|
| **SINDy** *(Sparse Identification of Nonlinear Dynamics)* | Discovery of the governing differential equation from data | Brunton, S. L., Proctor, J. L., & Kutz, J. N. (2016). *Discovering governing equations from data by sparse identification of nonlinear dynamical systems.* PNAS, 113(15), 3932–3937. [DOI](https://doi.org/10.1073/pnas.1517384113) |
| **AAA Algorithm** *(Adaptive Antoulas–Anderson)* | Rational approximation for continuous topological shaping (Splines) | Nakatsukasa, Y., Sète, O., & Trefethen, L. N. (2018). *The AAA algorithm for rational approximation.* SIAM Journal on Scientific Computing, 40(3), A1494–A1522. [DOI](https://doi.org/10.1137/16M1106122) |
| **FFT** *(Fast Fourier Transform)* | Dominant frequency detection in Returns and Volume (Sensor Layer) | Cooley, J. W., & Tukey, J. W. (1965). *An algorithm for the machine calculation of complex Fourier series.* Mathematics of Computation, 19(90), 297–301. [DOI](https://doi.org/10.1090/S0025-5718-1965-0178586-1) |
| **CUSUM** *(Cumulative Sum Control Chart)* | Detection of regime shifts (structural breaks) in market inertia | Page, E. S. (1954). *Continuous Inspection Schemes.* Biometrika, 41(1/2), 100–115. [DOI](https://doi.org/10.1093/biomet/41.1-2.100) |
| **Euler–Maruyama Method** | Numerical integration of SDEs for stochastic projection (Monte Carlo) | Maruyama, G. (1955). *Continuous Markov processes and stochastic equations.* Rendiconti del Circolo Matematico di Palermo, 4, 48–90. |

---

### 📖 Academic Citation (BibTeX)

If you use this engine, its methodological framework, or its benchmarks in your research, please cite the formal preprint:

```bibtex
@article{ussa2026kinetopus,
  title={Kinetopus Engine: A Parsimonious Physical-Mathematical Pipeline for Local-First Financial Time Series Forecasting using Sparse Identification of Dynamical Systems (SINDy)},
  author={Ussa Aponte, Juan Diego},
  journal={SSRN Electronic Journal},
  year={2026},
  note={Preprint ID 7431018},
  url={https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7431018}
}
```

**Principal Researcher:** Juan Diego Ussa Aponte ([ORCID: 0009-0008-9155-4653](https://orcid.org/0009-0008-9155-4653))

---

### Open-Source Dependencies

The computational stack relies on the Python scientific ecosystem:

- **[NumPy](https://numpy.org/)** — Vectorized matrix computation (core of all hot loops).
- **[SciPy](https://scipy.org/)** — Spline smoothing, optimization, and linear algebra.
- **[Streamlit](https://streamlit.io/)** — Interactive user interface (Dashboard).
- **[Plotly](https://plotly.com/)** — Dynamic visualizations of phase space and projections.
