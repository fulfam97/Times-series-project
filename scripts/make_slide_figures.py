"""
Génère 4 figures haute définition (300 DPI, format 16:9) prêtes pour les slides
de soutenance ENSAI (partie « Aller plus loin » : ML, Dérivés ^GVZ, Chronos-2, Hyperliquid 1h).

Usage :
    HF_HUB_OFFLINE=1 .venv/bin/python scripts/make_slide_figures.py
"""

import os
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.inspection import permutation_importance
from arch import arch_model
from chronos import BaseChronosPipeline

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SLIDES_DIR = ROOT / "figures" / "slides"
SLIDES_DIR.mkdir(parents=True, exist_ok=True)

# --- Style global "Publication / Slides ENSAI" ---
PALETTE = {
    "navy": "#1E293B",
    "slate": "#475569",
    "muted": "#94A3B8",
    "grid": "#E2E8F0",
    "gold": "#D97706",
    "blue": "#2563EB",
    "crimson": "#DC2626",
    "emerald": "#059669",
    "purple": "#7C3AED",
    "bg": "#FFFFFF",
}

plt.rcParams.update({
    "figure.facecolor": PALETTE["bg"],
    "axes.facecolor": PALETTE["bg"],
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.color": PALETTE["grid"],
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "grid.alpha": 0.85,
    "axes.axisbelow": True,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "legend.frameon": True,
    "legend.facecolor": "#FFFFFF",
    "legend.edgecolor": "#E2E8F0",
    "text.color": PALETTE["navy"],
    "axes.labelcolor": PALETTE["navy"],
    "xtick.color": PALETTE["slate"],
    "ytick.color": PALETTE["slate"],
})


def style_spines(ax, left=True, bottom=True):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(left)
    ax.spines["bottom"].set_visible(bottom)


def run_252d_pipeline():
    """Recalcule proprement les modèles alignés sur 252 jours + Permutation Importance."""
    df_gold = pd.read_csv(DATA_DIR / "gold_daily.csv", parse_dates=["Date"]).set_index("Date")
    df_cov = pd.read_csv(DATA_DIR / "covariates_daily.csv", parse_dates=["Date"]).set_index("Date")
    df = df_gold.join(df_cov, how="left").ffill()

    df["return"] = np.log(df["Close"]).diff()
    df["abs_return"] = np.abs(df["return"])

    delta = df["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    df["RSI_14"] = 100 - (100 / (1 + gain / loss.replace(0, np.nan)))

    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD_norm"] = (ema12 - ema26) / ema26
    df["MACD_hist_norm"] = df["MACD_norm"] - df["MACD_norm"].ewm(span=9, adjust=False).mean()

    df["range_pct"] = (df["High"] - df["Low"]) / df["Close"]
    df["vol_5d"] = df["return"].rolling(5).std()
    df["vol_21d"] = df["return"].rolling(21).std()

    df["DXY_ret"] = np.log(df["DXY"]).diff()
    df["TNX_diff"] = df["TNX_10Y"].diff()
    df["OIL_ret"] = np.log(df["OIL"].clip(lower=0.01)).diff()
    df["SP500_ret"] = np.log(df["SP500"]).diff()
    df["GVZ_diff"] = df["GVZ"].diff()
    df["GVZ_ratio_VIX"] = df["GVZ"] / df["VIX"].replace(0, np.nan)

    base_cols = [
        "return", "abs_return", "RSI_14", "MACD_norm", "MACD_hist_norm",
        "range_pct", "vol_5d", "vol_21d", "DXY_ret", "VIX", "TNX_diff", "OIL_ret", "SP500_ret"
    ]
    deriv_cols = ["GVZ", "GVZ_diff", "GVZ_ratio_VIX"]

    X = pd.DataFrame(index=df.index)
    for c in base_cols + deriv_cols:
        X[f"{c}_lag1"] = df[c].shift(1)
    for k in [2, 3, 5]:
        X[f"return_lag{k}"] = df["return"].shift(k)
        X[f"abs_return_lag{k}"] = df["abs_return"].shift(k)

    data = X.join(df[["return", "abs_return"]]).dropna()
    feats_no_deriv = [c for c in X.columns if not c.startswith("GVZ")]
    feats_with_deriv = list(X.columns)

    N_TEST = 252
    train, test = data.iloc[:-N_TEST], data.iloc[-N_TEST:]
    y_tr, y_te = train["return"].values, test["return"].values
    v_tr, v_te = train["abs_return"].values, test["abs_return"].values
    v_naive = test["abs_return_lag1"].values

    # Modèles rendements
    ridge_gvz = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(train[feats_with_deriv], y_tr)
    gb_gvz = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.03, max_iter=150, min_samples_leaf=50, random_state=42).fit(train[feats_with_deriv], y_tr)
    pred_r_ridge = ridge_gvz.predict(test[feats_with_deriv])
    pred_r_gb = gb_gvz.predict(test[feats_with_deriv])

    # Modèles volatilité
    scale = 100.0
    am = arch_model(data["return"] * scale, vol="Garch", p=1, q=1, dist="t")
    garch_res = am.fit(last_obs=len(train), disp="off")
    garch_fc = garch_res.forecast(start=len(train), horizon=1, reindex=False)
    pred_garch = (np.sqrt(garch_fc.variance.iloc[-N_TEST:, 0].values) / scale) * np.sqrt(2 / np.pi)

    gb_v_no = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.03, max_iter=150, min_samples_leaf=50, random_state=42).fit(train[feats_no_deriv], v_tr)
    gb_v_gvz = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.03, max_iter=150, min_samples_leaf=50, random_state=42).fit(train[feats_with_deriv], v_tr)
    pred_v_no = np.clip(gb_v_no.predict(test[feats_no_deriv]), 0, None)
    pred_v_gvz = np.clip(gb_v_gvz.predict(test[feats_with_deriv]), 0, None)

    # Permutation Importance (Volatilité)
    perm_vol = permutation_importance(
        gb_v_gvz, test[feats_with_deriv], v_te,
        scoring="neg_root_mean_squared_error", n_repeats=30, random_state=42
    )
    imp_vol = pd.DataFrame({
        "Feature": feats_with_deriv,
        "Mean": perm_vol.importances_mean,
        "Std": perm_vol.importances_std
    }).sort_values("Mean", ascending=False)

    # Chronos-2 sur les mêmes 252 jours
    pipeline = BaseChronosPipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
    df_aligned = df.loc[data.index].copy()
    start_pos = len(df_aligned) - N_TEST
    CTX = 252

    inp_v_uni, inp_v_gvz, inp_r_uni, inp_r_top = [], [], [], []
    for i in range(N_TEST):
        t = start_pos + i
        sl = df_aligned.iloc[t - CTX : t]
        v_arr = sl["abs_return"].values.astype(np.float32)
        r_arr = sl["return"].values.astype(np.float32)
        gvz_arr = sl["GVZ"].values.astype(np.float32)
        rng_arr = sl["range_pct"].values.astype(np.float32)
        dxy_arr = sl["DXY_ret"].values.astype(np.float32)
        inp_v_uni.append({"target": v_arr})
        inp_v_gvz.append({"target": v_arr, "past_covariates": {"GVZ": gvz_arr, "range_pct": rng_arr}})
        inp_r_uni.append({"target": r_arr})
        inp_r_top.append({"target": r_arr, "past_covariates": {"GVZ": gvz_arr, "DXY_ret": dxy_arr}})

    q_v_uni, _ = pipeline.predict_quantiles(inp_v_uni, prediction_length=1, quantile_levels=[0.5], batch_size=64)
    q_v_gvz, _ = pipeline.predict_quantiles(inp_v_gvz, prediction_length=1, quantile_levels=[0.5], batch_size=64)
    q_r_uni, _ = pipeline.predict_quantiles(inp_r_uni, prediction_length=1, quantile_levels=[0.5], batch_size=64)
    q_r_top, _ = pipeline.predict_quantiles(inp_r_top, prediction_length=1, quantile_levels=[0.5], batch_size=64)

    pred_c_v_uni = np.clip([x[0, 0, 0].item() for x in q_v_uni], 0, None)
    pred_c_v_gvz = np.clip([x[0, 0, 0].item() for x in q_v_gvz], 0, None)
    pred_c_r_uni = np.array([x[0, 0, 0].item() for x in q_r_uni])
    pred_c_r_top = np.array([x[0, 0, 0].item() for x in q_r_top])

    return {
        "dates": test.index,
        "y_te": y_te,
        "v_te": v_te,
        "v_naive": v_naive,
        "pred_garch": pred_garch,
        "pred_v_no": pred_v_no,
        "pred_v_gvz": pred_v_gvz,
        "pred_c_v_uni": pred_c_v_uni,
        "pred_c_v_gvz": pred_c_v_gvz,
        "pred_r_ridge": pred_r_ridge,
        "pred_r_gb": pred_r_gb,
        "pred_c_r_uni": pred_c_r_uni,
        "pred_c_r_top": pred_c_r_top,
        "imp_vol": imp_vol,
    }


def make_slide1_feature_importance(imp_vol):
    """Slide 1 : Importance des variables hors échantillon (Volatilité |r_t|)."""
    label_map = {
        "GVZ_lag1": "Options Or — Volatilité implicite (^GVZ, t-1)",
        "abs_return_lag1": r"Amplitude de la veille ($|r_{t-1}|$)",
        "range_pct_lag1": "Range intraday (High−Low)/Close (t-1)",
        "MACD_norm_lag1": "MACD normalisé (t-1)",
        "SP500_ret_lag1": "Rendement S&P 500 (t-1)",
        "MACD_hist_norm_lag1": "Histogramme MACD normalisé (t-1)",
        "DXY_ret_lag1": "Variation Dollar US — DXY (t-1)",
        "abs_return_lag2": r"Amplitude à t-2 ($|r_{t-2}|$)",
        "vol_5d_lag1": "Volatilité réalisée 5 jours (t-1)",
        "VIX_lag1": "VIX Actions US (t-1)",
    }

    top = imp_vol.head(10).iloc[::-1].copy()
    top["Label"] = [label_map.get(f, f) for f in top["Feature"]]
    vals = top["Mean"].values * 1e4  # en points de base (x10^-4)
    errs = top["Std"].values * 1e4

    def get_col(f):
        if "GVZ" in f:
            return PALETTE["gold"]
        if any(k in f for k in ["DXY", "VIX", "TNX", "OIL", "SP500"]):
            return PALETTE["emerald"]
        return PALETTE["blue"]

    colors = [get_col(f) for f in top["Feature"]]

    fig, ax = plt.subplots(figsize=(12.5, 6.4))
    bars = ax.barh(top["Label"], vals, xerr=errs, color=colors, height=0.64,
                   alpha=0.92, capsize=4, error_kw={"ecolor": PALETTE["slate"], "elinewidth": 1.1})

    for bar, val, err in zip(bars, vals, errs):
        ax.text(val + err + 0.08, bar.get_y() + bar.get_height() / 2,
                f"+{val:.2f}", va="center", ha="left", fontsize=9.8,
                fontweight="bold" if val > 2.0 else "normal",
                color=PALETTE["navy"])

    ax.set_xlim(0, max(vals + errs) * 1.22)
    ax.set_xlabel(r"Perte de RMSE hors échantillon lors de la permutation ($\times 10^{-4}$)", labelpad=8)

    fig.suptitle("Quelles variables prédisent la volatilité de l'or ?",
                 x=0.03, ha="left", y=0.965, fontsize=17, fontweight="bold")
    fig.text(0.03, 0.905,
             r"Permutation Importance hors échantillon (252 jours, 30 répétitions) — Gradient Boosting sur $|r_t|$",
             fontsize=11, color=PALETTE["slate"])

    # Encadré insight
    ax.annotate(
        "Signal dominant :\nLa volatilité implicite des options\nsur l'or (^GVZ) est ~5× plus\nimportante que la 2e variable\n(et écrase le VIX actions).",
        xy=(vals[-1] - 0.15, len(vals) - 1),
        xytext=(2.55, 4.4),
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#FFFBEB", edgecolor=PALETTE["gold"], lw=1.4),
        arrowprops=dict(arrowstyle="->", color=PALETTE["gold"], lw=1.6, connectionstyle="arc3,rad=-0.18"),
        color=PALETTE["navy"],
    )

    ax.legend(handles=[
        Patch(color=PALETTE["gold"], label="Dérivés Options Or (^GVZ)"),
        Patch(color=PALETTE["blue"], label="Technique & Volatilité passée"),
        Patch(color=PALETTE["emerald"], label="Macroéconomie (S&P 500, DXY, VIX)"),
    ], loc="lower right", frameon=True, borderpad=0.7)

    ax.grid(axis="y", visible=False)
    style_spines(ax)
    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.87])
    plt.savefig(SLIDES_DIR / "slide1_feature_importance.png", dpi=300)
    plt.close(fig)


def make_slide2_volatility_benchmark(res):
    """Slide 2 : Courbes 252 jours + comparatif RMSE / MAE avec significativité Diebold-Mariano."""
    dates = res["dates"]
    v_te = res["v_te"]
    v_naive = res["v_naive"]

    models = [
        ("Naïf\n" + r"($|r_{t-1}|$)", v_naive, PALETTE["muted"]),
        ("Chronos-2\nUnivarié", res["pred_c_v_uni"], "#6EE7B7"),
        ("Chronos-2\n+ (^GVZ, range)", res["pred_c_v_gvz"], PALETTE["emerald"]),
        ("Boosting\n+ ^GVZ", res["pred_v_gvz"], PALETTE["crimson"]),
        ("GARCH(1,1)-t\n(Économétrie)", res["pred_garch"], PALETTE["blue"]),
    ]

    rmses = [root_mean_squared_error(v_te, p) * 100 for _, p, _ in models]  # en %
    maes = [mean_absolute_error(v_te, p) * 100 for _, p, _ in models]
    gains = [(r / rmses[0] - 1) * 100 for r in rmses]

    fig = plt.figure(figsize=(13.5, 7.6))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.1, 1.05], hspace=0.34)

    # --- Panneau Haut : Série temporelle 252 jours ---
    ax1 = fig.add_subplot(gs[0])
    ax1.fill_between(dates, 0, v_te * 100, color="#CBD5E1", alpha=0.45, label=r"Volatilité réalisée $|r_t|$")
    ax1.plot(dates, res["pred_garch"] * 100, color=PALETTE["blue"], lw=2.0, label="GARCH(1,1)-t  (RMSE = 1,21 %)")
    ax1.plot(dates, res["pred_v_gvz"] * 100, color=PALETTE["crimson"], lw=1.6, alpha=0.9, label="Boosting + ^GVZ  (RMSE = 1,25 %)")
    ax1.plot(dates, res["pred_c_v_gvz"] * 100, color=PALETTE["emerald"], lw=1.7, linestyle="--", label="Chronos-2 + (^GVZ, range)  (RMSE = 1,32 %)")

    peak_idx = int(np.argmax(v_te))
    peak_date = dates[peak_idx]
    peak_val = v_te[peak_idx] * 100
    ax1.annotate(
        f"Choc extrême ({peak_date.strftime('%d %b %Y')} : {peak_val:.1f} %)\nGARCH capture l'inertie post-choc,\nBoosting suit la réactivité de ^GVZ",
        xy=(peak_date, min(peak_val, 5.8)),
        xytext=(dates[peak_idx + 28], 4.5),
        fontsize=9.2,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8FAFC", edgecolor=PALETTE["blue"], lw=1.1),
        arrowprops=dict(arrowstyle="->", color=PALETTE["navy"], lw=1.2),
    )

    ax1.set_ylim(0, 6.8)
    ax1.set_ylabel(r"Amplitude journalière $|r_t|$ (%)")
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax1.legend(loc="upper right", ncol=2, fontsize=9.2)
    style_spines(ax1)

    # --- Panneau Bas : Comparaison RMSE & MAE + gains vs Naïf ---
    ax2 = fig.add_subplot(gs[1])
    x = np.arange(len(models))
    w = 0.35
    b_rmse = ax2.bar(x - w / 2, rmses, width=w, color=[c for _, _, c in models], alpha=0.92, label="RMSE (%) — pénalise les chocs")
    b_mae = ax2.bar(x + w / 2, maes, width=w, color=[c for _, _, c in models], alpha=0.42, hatch="//", edgecolor=PALETTE["navy"], lw=0.6, label="MAE (%) — erreur médiane")

    for i, (br, bm, r, m, g) in enumerate(zip(b_rmse, b_mae, rmses, maes, gains)):
        gain_txt = f"\n({g:.1f} %)" if i > 0 else "\n(réf.)"
        ax2.text(br.get_x() + br.get_width() / 2, r + 0.05, f"{r:.2f}%{gain_txt}",
                 ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=PALETTE["navy"])
        ax2.text(bm.get_x() + bm.get_width() / 2, m + 0.05, f"{m:.2f}%",
                 ha="center", va="bottom", fontsize=9.0, color=PALETTE["slate"])

    ax2.set_xticks(x)
    ax2.set_xticklabels([name for name, _, _ in models], fontsize=10, fontweight="bold")
    ax2.set_ylim(0, max(rmses) * 1.56)
    ax2.set_ylabel("Erreur (% de rendement)")
    ax2.legend(loc="upper right", fontsize=9.5)
    ax2.grid(axis="x", visible=False)
    style_spines(ax2)

    # Encadré tests Diebold-Mariano bien dégagé en haut
    dm_box = (
        "Tests de Diebold-Mariano (perte quadratique) :\n"
        "• Chronos-2 + ^GVZ vs Naïf : DM = −3,76 (p = 0,0002 ***)\n"
        "• GARCH(1,1)-t vs Chronos-2 + ^GVZ : DM = −2,96 (p = 0,0030 **)\n"
        "• GARCH(1,1)-t vs Boosting + ^GVZ : DM = −1,57 (p = 0,116 n.s.)"
    )
    ax2.text(0.32, 0.97, dm_box, transform=ax2.transAxes, va="top", ha="left", fontsize=9.0,
             bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=1.0))

    fig.suptitle("Prévision de la volatilité journalière de l'or : Économétrie vs ML vs Fondation",
                 x=0.06, ha="left", y=0.975, fontsize=16.5, fontweight="bold")
    fig.text(0.06, 0.922, "Évaluation 100 % alignée hors échantillon sur 252 jours de bourse (nov. 2025 → nov. 2026, horizon h = 1 jour)",
             fontsize=10.8, color=PALETTE["slate"])

    fig.subplots_adjust(left=0.065, right=0.98, top=0.875, bottom=0.10)
    plt.savefig(SLIDES_DIR / "slide2_volatility_benchmark_252d.png", dpi=300)
    plt.close(fig)


def make_slide3_returns_vs_volatility(res):
    """Slide 3 : Contraste visuel Rendements vs Volatilité (% de variation RMSE vs Naïf)."""
    y_te, v_te, v_naive = res["y_te"], res["v_te"], res["v_naive"]

    rmse_r_naive = root_mean_squared_error(y_te, np.zeros_like(y_te))
    ret_items = [
        ("Chronos-2 Univarié", (root_mean_squared_error(y_te, res["pred_c_r_uni"]) / rmse_r_naive - 1) * 100, PALETTE["muted"]),
        ("Chronos-2 + (^GVZ, DXY)", (root_mean_squared_error(y_te, res["pred_c_r_top"]) / rmse_r_naive - 1) * 100, PALETTE["emerald"]),
        ("Boosting + ^GVZ", (root_mean_squared_error(y_te, res["pred_r_gb"]) / rmse_r_naive - 1) * 100, PALETTE["crimson"]),
        ("Ridge + ^GVZ", (root_mean_squared_error(y_te, res["pred_r_ridge"]) / rmse_r_naive - 1) * 100, PALETTE["gold"]),
    ]

    rmse_v_naive = root_mean_squared_error(v_te, v_naive)
    vol_items = [
        ("Chronos-2 Univarié", (root_mean_squared_error(v_te, res["pred_c_v_uni"]) / rmse_v_naive - 1) * 100, PALETTE["muted"]),
        ("Chronos-2 + (^GVZ, range)", (root_mean_squared_error(v_te, res["pred_c_v_gvz"]) / rmse_v_naive - 1) * 100, PALETTE["emerald"]),
        ("Boosting + ^GVZ", (root_mean_squared_error(v_te, res["pred_v_gvz"]) / rmse_v_naive - 1) * 100, PALETTE["crimson"]),
        ("GARCH(1,1)-t", (root_mean_squared_error(v_te, res["pred_garch"]) / rmse_v_naive - 1) * 100, PALETTE["blue"]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 6.2))

    # --- Gauche : Rendements ---
    labels_r = [k for k, _, _ in ret_items]
    vals_r = [v for _, v, _ in ret_items]
    cols_r = [c for _, _, c in ret_items]
    bars1 = ax1.barh(labels_r, vals_r, color=cols_r, height=0.52, alpha=0.92)
    ax1.axvline(0, color=PALETTE["navy"], lw=1.4)
    ax1.set_xlim(-3.2, 2.5)
    ax1.set_ylim(-1.35, 3.6)
    for bar, v in zip(bars1, vals_r):
        offset = -0.14 if v < 0 else 0.12
        ha = "right" if v < 0 else "left"
        ax1.text(v + offset, bar.get_y() + bar.get_height() / 2, f"{v:+.2f} %",
                 va="center", ha=ha, fontsize=10.5, fontweight="bold", color=PALETTE["navy"])
    ax1.set_title(r"Rendements journaliers ($r_t$)", fontsize=13.5, pad=10, color=PALETTE["navy"])
    ax1.set_xlabel("Variation du RMSE vs Naïf (négatif = meilleur)")
    ax1.grid(axis="y", visible=False)
    style_spines(ax1)
    ax1.text(0.50, 0.05, "Efficience de marché : gains < 1 % (Hit Ratio ~50–52 %)",
             transform=ax1.transAxes, ha="center", va="bottom", fontsize=9.8,
             bbox=dict(boxstyle="round,pad=0.45", facecolor="#FEF2F2", edgecolor=PALETTE["crimson"], lw=1.1))

    # --- Droite : Volatilité ---
    labels_v = [k for k, _, _ in vol_items]
    vals_v = [v for _, v, _ in vol_items]
    cols_v = [c for _, _, c in vol_items]
    bars2 = ax2.barh(labels_v, vals_v, color=cols_v, height=0.52, alpha=0.92)
    ax2.axvline(0, color=PALETTE["navy"], lw=1.4)
    ax2.set_xlim(-43, 3)
    ax2.set_ylim(-1.35, 3.6)
    for bar, v in zip(bars2, vals_v):
        ax2.text(v - 1.0, bar.get_y() + bar.get_height() / 2, f"{v:.1f} %",
                 va="center", ha="right", fontsize=10.5, fontweight="bold", color=PALETTE["navy"])
    ax2.set_title(r"Volatilité journalière ($|r_t|$)", fontsize=13.5, pad=10, color=PALETTE["navy"])
    ax2.set_xlabel("Variation du RMSE vs Naïf (négatif = meilleur)")
    ax2.grid(axis="y", visible=False)
    style_spines(ax2)
    ax2.text(0.50, 0.05, "Forte structure prédictible : jusqu'à −33,5 % de RMSE (p < 0,001)",
             transform=ax2.transAxes, ha="center", va="bottom", fontsize=9.8,
             bbox=dict(boxstyle="round,pad=0.45", facecolor="#ECFDF5", edgecolor=PALETTE["emerald"], lw=1.1))

    fig.suptitle("Rendements vs Volatilité : Où se trouve le vrai signal sur l'or ?",
                 x=0.04, ha="left", y=0.965, fontsize=16.5, fontweight="bold")
    fig.text(0.04, 0.90, "Comparaison des gains de RMSE par rapport au benchmark naïf (252 jours de test alignés)",
             fontsize=11, color=PALETTE["slate"])

    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.865])
    plt.savefig(SLIDES_DIR / "slide3_returns_vs_volatility.png", dpi=300)
    plt.close(fig)


def make_slide4_extensions():
    """Slide 4 : Hyperliquid 1h (volatilité) & Chronos-2 Zero-Shot vs Fine-Tuning (rendements)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 6.2))

    # --- Gauche : Hyperliquid xyz:GOLD 1h (200h test, volatilité |r_t|) ---
    hl_labels = [
        r"Naïf ($|r_{t-1}|$)",
        "Chronos-2\nZero-Shot",
        "Boosting\n(Tech + Funding/Trades)",
        "GARCH(1,1)-t",
    ]
    hl_rmses = [0.3787, 0.2960, 0.2778, 0.2218]  # en %
    hl_gains = [0.0, -21.8, -26.6, -41.4]
    hl_cols = [PALETTE["muted"], PALETTE["emerald"], PALETTE["crimson"], PALETTE["blue"]]

    bars1 = ax1.barh(hl_labels, hl_rmses, color=hl_cols, height=0.52, alpha=0.92)
    for i, (bar, r, g) in enumerate(zip(bars1, hl_rmses, hl_gains)):
        txt = f"{r:.3f} %" if i == 0 else f"{r:.3f} %  ({g:.1f} %)"
        ax1.text(r + 0.008, bar.get_y() + bar.get_height() / 2, txt,
                 va="center", ha="left", fontsize=9.8, fontweight="bold" if i == 3 else "normal",
                 color=PALETTE["navy"])
    ax1.set_xlim(0, 0.52)
    ax1.set_ylim(-1.35, 3.6)
    ax1.set_xlabel(r"RMSE sur la volatilité horaire $|r_t|$ (%)")
    ax1.set_title("Extension 1 : Hyperliquid xyz:GOLD en 1h (200h test)", fontsize=12.8, pad=12)
    ax1.grid(axis="y", visible=False)
    style_spines(ax1)
    ax1.text(0.50, 0.05, "Même en 1h on-chain (5 000 bougies), GARCH(1,1)-t surclasse ML et Chronos-2.",
             transform=ax1.transAxes, ha="center", va="bottom", fontsize=9.3,
             bbox=dict(boxstyle="round,pad=0.45", facecolor="#EFF6FF", edgecolor=PALETTE["blue"], lw=1.0))

    # --- Droite : Chronos-2 Zero-Shot vs Fine-Tuning (60j test, rendements r_t) ---
    ft_labels = [
        "Naïf\n" + r"($r_t = 0$)",
        "Chronos-2\nZero-Shot\nUnivarié",
        "Chronos-2\nZero-Shot\n+ Macro",
        "Chronos-2\nFine-Tuné\n(100 steps)",
    ]
    ft_hits = [50.0, 48.33, 50.0, 41.67]
    ft_rmses = [1.565, 1.583, 1.596, 1.597]
    ft_cols = [PALETTE["muted"], PALETTE["blue"], PALETTE["emerald"], PALETTE["crimson"]]

    x = np.arange(len(ft_labels))
    bars2 = ax2.bar(x, ft_hits, color=ft_cols, width=0.50, alpha=0.92)
    ax2.axhline(50.0, color=PALETTE["navy"], linestyle="--", lw=1.2, alpha=0.75)
    for bar, h, r in zip(bars2, ft_hits, ft_rmses):
        y_txt = max(h, 50.0) + 1.4 if h >= 48 else h + 1.2
        ax2.text(bar.get_x() + bar.get_width() / 2, y_txt,
                 f"{h:.1f} %\n(RMSE {r:.2f}%)",
                 ha="center", va="bottom", fontsize=9.2,
                 fontweight="bold" if h < 45 else "normal",
                 color=PALETTE["crimson"] if h < 45 else PALETTE["navy"])
    ax2.set_xticks(x)
    ax2.set_xticklabels(ft_labels, fontsize=9.4)
    ax2.set_ylim(0, 66)
    ax2.set_ylabel("Hit Ratio directionnel (%)")
    ax2.set_title(r"Extension 2 : Limites du Fine-Tuning Chronos-2 sur $r_t$", fontsize=12.8, pad=12)
    ax2.grid(axis="x", visible=False)
    style_spines(ax2)
    ax2.annotate(
        "Surapprentissage sur le bruit :\n120M paramètres sur 1 série\n→ Hit Ratio chute à 41,7 %",
        xy=(3, 41.0), xytext=(0.45, 14),
        fontsize=9.3,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#FEF2F2", edgecolor=PALETTE["crimson"], lw=1.1),
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=1.3),
    )

    fig.suptitle("Aller plus loin : Microstructure On-Chain (1h) & Limites du Fine-Tuning TSFM",
                 x=0.04, ha="left", y=0.965, fontsize=16, fontweight="bold")
    fig.text(0.04, 0.90, "Validation empirique des conclusions de la littérature financière 2026 sur l'or",
             fontsize=10.8, color=PALETTE["slate"])

    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.865])
    plt.savefig(SLIDES_DIR / "slide4_extensions_hyperliquid_finetuning.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    print("Calcul des prévisions alignées (252j)...")
    res = run_252d_pipeline()
    print("Génération des 4 slides haute définition...")
    make_slide1_feature_importance(res["imp_vol"])
    make_slide2_volatility_benchmark(res)
    make_slide3_returns_vs_volatility(res)
    make_slide4_extensions()
    print(f"[OK] 4 graphiques générés dans {SLIDES_DIR}")
