# Prévision du cours et de la volatilité de l'or (`GC=F`)

**Projet *Advanced Time Series* — ENSAI (3A)**

Étude économétrique et Machine Learning du cours de l'or (`GC=F` / XAU/USD) : de la prévision des rendements journaliers à la modélisation de la volatilité conditionnelle et son application à la gestion du risque (**Value-at-Risk 99 %**).

---

## Données

Toutes les données quotidiennes sont récupérées programmatiquement (`2005–2026`, échantillon commun avec `^GVZ` sur `2008-06-05 → 2026-12-02` : **4 401 jours d'entraînement** et **252 jours de test**, soit 1 an de bourse) :

- `data/gold_daily.csv` : OHLCV quotidien de l'or (`GC=F`, Yahoo Finance).
- `data/covariates_daily.csv` : covariables macro et dérivés (`DXY`, `VIX`, `TNX_10Y`, `OIL`, `SP500`, `^GVZ`).
- `data/extra_macro_gpr.csv` : données externes quotidiennes pour l'extension risque — indice de risque géopolitique **GPRD** (Caldara & Iacoviello / Fed), taux réels US 10 ans (**TIPS `DFII10`**) et inflation anticipée (**`T10YIE`**, FRED).

---

## Organisation des notebooks

| Notebook | Contenu |
| :--- | :--- |
| `notebooks/01_eda.ipynb` | Analyse exploratoire, non-normalité (queues lourdes, QQ-plots), tests de stationnarité (ADF/KPSS) et clusters de volatilité |
| `notebooks/02_arima.ipynb` | Modélisation univariée **ARIMA** des log-rendements $r_t$ vs marche aléatoire |
| `notebooks/02b_farima.ipynb` | Modélisation **FARIMA** : test de mémoire longue sur $r_t$ et sur l'amplitude $\|r_t\|$ |
| `notebooks/03_garch.ipynb` | Volatilité conditionnelle **GARCH / GARCH-X (`GVZ² + SP500²`) Skew-$t$**, walk-forward (`REFIT = 20`) et backtesting VaR |
| `notebooks/04_ml.ipynb` | Modèles **Machine Learning** (`Ridge`, `Gradient Boosting`) avec validation temporelle (`TimeSeriesSplit`) et tests de Diebold-Mariano |
| `notebooks/04b_chronos.ipynb` | Exploration du modèle de fondation **Chronos-2** (Zero-Shot et Fine-Tuning) |
| `notebooks/04d_ml_derivatives.ipynb` | Benchmark complet (horizon paramétrable `HORIZON`) : Tech + Macro + `^GVZ` + `GPRD`/`TIPS` + **Permutation Importance** + Chronos-2 + VaR 99 % |
| `notebooks/05_volatility_var_extension.ipynb` | **Version synthétique** orientée soutenance : volatilité $\|r_t\|$, **VaR 99 %** harmonisée avec `03_garch` (`REFIT = 20`), zones Bâle et fiche mémo |

---

## Principaux résultats ($h = 1$ jour, 252 jours hors échantillon)

1. **Rendements journaliers ($r_t$) :** aucun modèle (ARIMA, FARIMA, GARCH, ML, Chronos-2) ne bat significativement la marche aléatoire ($\hat{r}_t = 0$, RMSE $\approx 1{,}84\,\%$).
2. **Volatilité journalière ($\|r_t\|$) :** fortement prévisible. L'apport de la volatilité implicite des options (**`^GVZ`**) et des variables exogènes (**`SP500²`**, risque géopolitique **`GPRD`**, taux réels **`TIPS`**) place **`GARCH-X Skew-t`** (`RMSE = 0.01239`) et **`Boosting (+ GVZ + GPRD & TIPS)`** (`RMSE = 0.01240`) largement devant `GARCH(1,1)` pur (`0.01277`) et le naïf (`0.01831`). En zéro-shot, **`Chronos-2`** (`0.01267`) bat déjà `GARCH(1,1)` sans entraînement sur l'or.
3. **Application Risque — Backtesting VaR 99 % à 1 jour** *(cible : ~2,5 dépassements = 1 %, zones Bâle CRR art. 366)* :
   - **VaR Statique Normale** : `21` dépassements (`8,33 %`) $\to$ **Zone rouge** ($m_c = 4{,}00$).
   - **VaR `GARCH-X Skew-t`** & **VaR `Boosting (+ GVZ + GPRD)`** : `5` dépassements (`1,98 %`, Kupiec $p = 0{,}166$) $\to$ **Zone jaune** ($m_c = 3{,}40$).
   - **VaR `Chronos-2` Zero-Shot** : `3` dépassements (`1,19 %`, Kupiec $p = 0{,}768$) $\to$ **Zone verte** ($m_c = 3{,}00$).

---

## Installation & exécution rapide

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# (Optionnel) Mettre à jour les données Yahoo Finance
python scripts/download_data.py
```

Ouvrir ensuite les notebooks dans `notebooks/` avec le kernel `.venv`.
