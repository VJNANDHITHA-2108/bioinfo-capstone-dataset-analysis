from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
import matplotlib.pyplot as plt

DATA_DIR = Path("data")
OUT_DIR = Path("outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

expr_path = DATA_DIR / "expression.csv"
meta_path = DATA_DIR / "metadata.csv"

if expr_path.exists() and meta_path.exists():
    expr = pd.read_csv(expr_path, index_col=0)
    meta = pd.read_csv(meta_path).set_index("sample_id")
    samples = [s for s in expr.columns if s in meta.index]
    expr = expr[samples]
    groups = meta.loc[samples, "group"]
    unique_groups = list(groups.unique())
    if len(unique_groups) != 2:
        raise ValueError(f"Expected 2 groups, got: {unique_groups}")
    g_a, g_b = unique_groups
    source_note = "user_public_dataset"
else:
    # Placeholder demo ONLY until you add a real GEO/Kaggle/UCI table + metadata
    rng = np.random.default_rng(42)
    n_features, n_per_group = 500, 12
    base = rng.lognormal(mean=4.0, sigma=0.6, size=(n_features, n_per_group * 2))
    base[:25, n_per_group:] *= 2.4  # injected shift in first 25 features
    cols = [f"S{i:02d}" for i in range(n_per_group * 2)]
    expr = pd.DataFrame(np.log2(base + 1.0), columns=cols)
    expr.index = [f"GENE_{i:04d}" for i in range(n_features)]
    g_a, g_b = "Control", "Treated"
    groups = pd.Series([g_a] * n_per_group + [g_b] * n_per_group, index=cols)
    source_note = "synthetic_placeholder_replace_before_submission"

idx_a = groups[groups == g_a].index
idx_b = groups[groups == g_b].index

rows = []
for feature, vals in expr.iterrows():
    a = vals.loc[idx_a].to_numpy(dtype=float)
    b = vals.loc[idx_b].to_numpy(dtype=float)
    t_stat, p_welch = stats.ttest_ind(b, a, equal_var=False, nan_policy="omit")
    _, p_mw = stats.mannwhitneyu(b, a, alternative="two-sided")
    log2_fc = float(np.nanmean(b) - np.nanmean(a))
    rows.append({
        "feature": feature,
        "mean_a": float(np.nanmean(a)),
        "mean_b": float(np.nanmean(b)),
        "log2_fc_b_vs_a": log2_fc,
        "p_welch": float(p_welch),
        "p_mann_whitney": float(p_mw),
        "source": source_note,
    })

res = pd.DataFrame(rows)
_, q_welch, _, _ = multipletests(res["p_welch"].fillna(1.0), method="fdr_bh")
res["q_welch_bh"] = q_welch
res = res.sort_values(["q_welch_bh", "p_welch"]).reset_index(drop=True)
res.to_csv(OUT_DIR / "results_table.csv", index=False)

# Volcano-style summary plot
plt.figure(figsize=(7, 4.5))
neg_log10_q = -np.log10(np.clip(res["q_welch_bh"], 1e-300, 1.0))
sig = (res["q_welch_bh"] < 0.05) & (res["log2_fc_b_vs_a"].abs() >= 1.0)
plt.scatter(res.loc[~sig, "log2_fc_b_vs_a"], neg_log10_q[~sig], s=14, alpha=0.6, label="Not significant")
plt.scatter(res.loc[sig, "log2_fc_b_vs_a"], neg_log10_q[sig], s=18, alpha=0.9, label="FDR < 0.05 & |log2FC| >= 1")
plt.axhline(-np.log10(0.05), linestyle="--", linewidth=1)
plt.xlabel(f"Mean difference ({g_b} - {g_a})")
plt.ylabel("-log10(BH FDR q-value)")
plt.title("Two-Group Differential Analysis (Benjamini-Hochberg FDR)")
plt.legend()
plt.tight_layout()
plt.savefig(OUT_DIR / "summary_plot.png", dpi=200)
