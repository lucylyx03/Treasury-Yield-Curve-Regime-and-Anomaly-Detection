<div align="center">

# Treasury Yield Curve Risk Framework
### Factor analysis, regime clustering and tail-event detection for U.S. Treasury yields

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Factor Analysis](https://img.shields.io/badge/Factor_Analysis-5B4B8A?style=flat-square)
![Agglomerative Clustering](https://img.shields.io/badge/Agglomerative_Clustering-2F6FB5?style=flat-square)
![Isolation Forest](https://img.shields.io/badge/Isolation_Forest-D64545?style=flat-square)

</div>

---

Machine Learning final project (Group 6). The notebook first teaches Factor Analysis on simulated data with a known structure, then applies it to a real market-risk problem.

## What it does

Nine U.S. Treasury yields move together every day. Instead of tracking nine series, this project compresses their daily changes into **three systematic drivers**, then uses those drivers to answer two risk questions:

1. **Which kind of market day is it?** (calm, long-end driven, front-end driven, high stress)
2. **Is today a tail event?** (rare days where the drivers move far more than usual)

| | |
|---|---|
| **Data** | Daily Treasury constant-maturity yields from FRED: 1M, 3M, 6M, 1Y, 2Y, 5Y, 10Y, 20Y, 30Y. 2010-01-04 to 2024-12-31 |
| **Model input** | Daily yield changes in basis points, standardized with training-period statistics |
| **Train / test** | Chronological split: train 2010 to 2019 (2,500 days), test 2020 to 2024 (1,251 days). Never a random split |
| **Why changes, not levels** | Short-horizon bond P&L follows yield changes, and changes keep long-run trends from dominating the factors |

## Pipeline

```mermaid
flowchart LR
    A[("9 Treasury yields<br/>FRED, daily")] --> B["Daily changes<br/>standardized"]
    B --> C["Factor Analysis<br/>3 factors, varimax"]
    C --> D["Out-of-sample check<br/>2020 to 2024"]
    C --> E["Agglomerative clustering<br/>4 market regimes"]
    C --> F["Isolation Forest<br/>2% tail events"]
    E --> G(["Regime + tail alert<br/>per day"])
    F --> G

    style A fill:#eef,stroke:#88a
    style G fill:#efe,stroke:#8a8
```

![Yields](docs/img/yields.png)

## Results

### 1. Three factors drive the curve

Factor Analysis (maximum likelihood, varimax rotation) is fitted on the training period. Kaiser's rule and parallel analysis both point to 2 factors. **3 are kept** because the third is close to significant and matches the classic level, slope and curvature view of yield curves (Litterman and Scheinkman, 1991).

![Scree plot](docs/img/scree.png)

| Factor | Where it loads | Variance explained |
|---|---|---|
| Factor 1 | Long end (10Y, 20Y, 30Y, loadings 0.90 to 0.97) | 38.5% |
| Factor 2 | Front end (3M, 6M, 1Y) | 16.1% |
| Factor 3 | Intermediate (2Y, 5Y) | 15.3% |
| **Total** | | **69.8%** |

Varimax makes the factors easier to read but means they are not the textbook level, slope and curvature trio exactly.

| Loadings | Variance explained |
|---|---|
| <img src="docs/img/loadings.png" width="420" alt="Factor loadings"> | <img src="docs/img/variance.png" width="420" alt="Variance explained"> |

### 2. The factor model weakens out of sample, at the front end

Applying the 2010 to 2019 factor structure to 2020 to 2024, reconstruction error (RMSE, standardized units) rises from **0.512 to 1.182**. The deterioration is concentrated in short maturities: the 1M error goes from 0.94 to 2.57, 3M from 0.76 to 1.56 and 1Y from 0.63 to 1.46, while 5Y to 30Y barely change. The COVID shock and the 2022 to 2023 tightening cycle moved the front end in ways the pre-2020 structure did not capture.

![Reconstruction error](docs/img/reconstruction_rmse.png)

### 3. Four market regimes

Agglomerative clustering (Ward linkage, 4 clusters) on the daily factor shocks gives:

| Regime | Days | Character |
|---|---:|---|
| 2: Baseline | 2,382 | Small shocks on all factors, normal market |
| 1: Long-end dominant | 816 | Strong positive Factor 1 shock |
| 0: Front-end / downward curvature | 441 | Large negative Factor 2 and 3 shocks |
| 3: High stress | 112 | Very large positive Factor 2 and 3 shocks, highest volatility |

### 4. Tail events

Isolation Forest on the three factor shocks, with the contamination rate set to 2%, flags **75 of 3,751 days**. The count is 2% by design; what matters is where they fall.

- **Stress regimes hold most of them:** 26% of regime 3 days (29 of 112) and 7% of regime 0 days (30 of 441) are flagged, against 0.3% in the baseline regime.
- **Timing:** flags cluster around 2020 (COVID shock) and 2022 to 2023 (inflation and aggressive tightening), with scattered earlier ones in 2010 to 2014.
- **Shape, not level:** on flagged days the Factor 2 shock has a standard deviation of 7.49 versus 1.15 on normal days, and Factor 3 3.93 versus 1.07. Factor 1 only goes from 1.00 to 2.50. Extreme days distort the shape of the curve more than they shift it up or down.

![Regimes and tail events](docs/img/regimes.png)

![Factor volatility on tail days](docs/img/anomaly_volatility.png)

## Warm-up: Factor Analysis on simulated data

Before touching real data, the notebook generates 500 observations from 3 known latent factors, fits Factor Analysis and checks that the planted loading structure is recovered. A sensitivity check shows 2, 3 and 4 factors explaining 56.2%, 79.5% and 81.0% of the variance, so the third factor adds a lot and the fourth very little.

## Limitations

- The third factor is kept for interpretability, not because it passes the statistical rules.
- The factor structure is not stable after 2020, especially for short maturities, so a model like this needs periodic re-estimation.
- The number of regimes (4) and the tail-event share (2%) are chosen, not estimated.
- Regimes and tail flags describe the factor shocks; they are not a forecasting model.

## Repository structure

```text
Treasury-Yield-Curve-Risk-Framework/
├── Treasury_Yield_Curve_Risk_Framework.ipynb   # full analysis, saved with outputs
├── data/                                       # FRED daily yields, one CSV per maturity (DGS1MO ... DGS30)
├── docs/
│   ├── notebook.html                           # the notebook rendered as HTML
│   └── img/                                    # figures used in this README
├── scripts/
│   └── make_figures.py                         # draws the README figures
└── README.md
```

The notebook ends with an interactive ipywidgets demo of Factor Analysis (it only runs when the notebook is opened in Jupyter).

**Run it:** `pip install factor_analyzer scikit-learn statsmodels seaborn pandas`, then open the notebook from the repository root so that the `data/` folder is found.

All numbers in this README come from the notebook outputs. Data source: FRED (Federal Reserve Economic Data).
