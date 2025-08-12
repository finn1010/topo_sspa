import os
import pandas as pd
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import warnings

warnings.filterwarnings("ignore", message=".*Series.__getitem__ treating keys as positions is deprecated.*")

network_type = "structure"
effect_dir = f"/Users/finnkane/Desktop/topo_sspa_finn/R3_GSP/effect_sizes/{network_type}"
qualities_dir = f"/Users/finnkane/Desktop/topo_sspa_finn/R1_topo_qualities/{network_type}"
metrics = ["fiedler_projection", "z_sum"]
network_features = [
    "algebraic_connectivity", "avg_clustering", "betweenness_centralization",
    "assortativity", "modularity", "laplacian_spread", "n_nodes",
    "density", "avg_path_len"
]
base_output_dir = "/Users/finnkane/Desktop/topo_sspa_finn/causal_outputs/no_density"
os.makedirs(base_output_dir, exist_ok=True)
save_path = os.path.join(base_output_dir, f"{network_type}.csv")

all_data = []
for file in os.listdir(effect_dir):
    if not file.endswith(".csv"):
        continue
    study_id = file.replace(".csv", "")
    effect_path = os.path.join(effect_dir, file)
    quality_path = os.path.join(qualities_dir, f"{study_id}_topo_qualities.csv")
    if not os.path.isfile(effect_path) or not os.path.isfile(quality_path):
        continue
    df_effect = pd.read_csv(effect_path)
    df_qual = pd.read_csv(quality_path)
    if "pathway_id" not in df_effect.columns:
        continue
    df_wide = df_effect.pivot(index="pathway_id", columns="metric", values="cliffs_delta").reset_index()
    if "fiedler_projection" in df_wide.columns and "z_sum" in df_wide.columns:
        df_wide["log_ratio"] = np.where(
            (df_wide["fiedler_projection"].abs() > 0) & (df_wide["z_sum"].abs() > 0),
            np.log(df_wide["fiedler_projection"].abs() / df_wide["z_sum"].abs()),
            np.nan
        )
    df_merged = df_wide.merge(df_qual, on="pathway_id", how="left")
    df_merged["study_id"] = study_id
    all_data.append(df_merged)

df_all = pd.concat(all_data, ignore_index=True)

if os.path.exists(save_path):
    df_results = pd.read_csv(save_path)
    completed = set(zip(df_results["metric"], df_results["feature"]))
else:
    df_results = pd.DataFrame()
    completed = set()

results = df_results.to_dict(orient="records")

for metric in metrics:
    if metric not in df_all.columns:
        continue
    for feature in network_features:
        if feature not in df_all.columns:
            continue
        if (metric, feature) in completed:
            continue
        df_feat = df_all.dropna(subset=["log_ratio", feature, "n_nodes"]).copy()
        df_feat = df_feat.rename(columns={feature: "feature_value"})
        df_feat["effect_size"] = df_feat["log_ratio"]
        if df_feat.empty:
            continue
        if df_feat["effect_size"].nunique() < 2:
            continue
        if df_feat["feature_value"].nunique() < 2:
            continue
        formula = "effect_size ~ feature_value + n_nodes + C(study_id)"
        model = smf.ols(formula=formula, data=df_feat).fit()
        coef = model.params["feature_value"]
        pval = model.pvalues["feature_value"]
        ci = model.conf_int(alpha=0.15).loc["feature_value"]
        ci_lower, ci_upper = ci[0], ci[1]
        results.append({
            "metric": metric,
            "feature": feature,
            "reg_coef": coef,
            "pval": pval,
            "ci_lower": ci_lower,
            "ci_upper": ci_upper
        })
        pd.DataFrame(results).to_csv(save_path, index=False)

df_results = pd.DataFrame(results)

fig, ax = plt.subplots(figsize=(10, 6))
for metric in metrics:
    subset = df_results[df_results["metric"] == metric]
    ax.errorbar(
        subset["feature"], subset["reg_coef"],
        yerr=[subset["reg_coef"] - subset["ci_lower"], subset["ci_upper"] - subset["reg_coef"]],
        fmt="o", label=metric, capsize=5
    )

ax.axhline(0, color="grey", linestyle="--", linewidth=0.8)
ax.set_ylabel("Effect size (Cliff’s delta) coefficient")
ax.set_title("Effect of Network Features on Cliff’s Delta\n(Adjusted for n_nodes and study_id)")
ax.legend(title="Metric")
plt.xticks(rotation=45)
plt.tight_layout()
plt.grid(False)
plt.show()

print(df_results[["metric", "feature", "reg_coef", "pval"]].round(3))
