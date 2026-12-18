import json
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from canarywatch.paths import CACHE_PATH
from canarywatch.reader import get_metric, get_metrics

exp_id = os.environ.get("OUTLIERS_EXP_ID", "13")
file_path = f"{CACHE_PATH}/prov/run_{exp_id}/metrics.json"
start_at = 0


with open(file_path) as f:
    data = json.load(f)
print(get_metrics(data))
indices = get_metric(data, metric="Indices", sort_by="time")["value"]
df1 = get_metric(data, "Loss", start_at=start_at, sort_by="time")
is_outlier = get_metric(data, "Outlier", start_at=start_at, sort_by="time")["value"]
is_outlier = [any(o) for o in is_outlier]
print(pd.Series(is_outlier).value_counts())

# epochs = df1["epoch"]
# df1.to_csv("loss_noshuffle.csv")


sns.set_theme(rc={"figure.figsize": (19.7, 8.27)})
color = "tab:blue"
sns.lineplot(data=df1, x="time", y="value", color=color)
plt.title("Loss at each step of the training (red lines are outliers)")
plt.ylabel("Loss (MSE)")
plt.xlabel("Batch")
# plt.xticks(df1["time"], ["No" if not o else "Yes" for o in is_outlier], rotation=90)
# for position in df1[is_outlier]["time"]:
#     plt.axvline(x=position, color='red', linestyle='--')  # Customize the line color and style

plt.tight_layout()
plt.savefig("loss_noshuffle.png")
plt.close()


# df1 = get_metric(data, "Backward_time", start_at=start_at, sort_by="time")
# # df1 = df1[df1.index % 2 == 1]
# sns.set_theme(rc={'figure.figsize': (19.7, 8.27)})
# sns.lineplot(data=df1, x="time", y="value", color=color, ci=None)
# plt.title("Backward_time")
# # plt.xticks(df1["time"], ["No" if not o else "Yes" for o in is_outlier], rotation=90)
# print(len(df1), len(is_outlier))
# for position in df1[is_outlier]["time"]:
#     plt.axvline(x=position, color='red', linestyle='--')  # Customize the line color and style

# plt.tight_layout()
# plt.savefig(f"Backward_time.png")
# plt.close()

# df1 = get_metric(data, "Step_time", start_at=start_at, sort_by="time")
# df1["epoch"] = epochs
# sns.set_theme(rc={'figure.figsize': (19.7, 8.27)})
# sns.lineplot(data=df1, x="time", y="value", color=color)
# for position in df1[is_outlier]["time"]:
#     plt.axvline(x=position, color='red', linestyle='--')  # Customize the line color and style

# # plt.xticks(df1["time"], ["No" if not o else "Yes" for o in is_outlier], rotation=90)
# plt.title("Step_time_Context")
# plt.tight_layout()
# plt.savefig(f"Step_time.png")
# plt.close()


# df1 = get_metric(data, "gpu_power_usage", start_at=start_at, sort_by="time")
# df1["epoch"] = epochs
# sns.set_theme(rc={'figure.figsize': (19.7, 8.27)})
# sns.lineplot(data=df1, x="time", y="value", color=color)
# plt.title("gpu_power_usage")
# # plt.xticks(df1["time"], ["No" if not o else "Yes" for o in is_outlier], rotation=90)
# for position in df1[is_outlier]["time"]:
#     plt.axvline(x=position, color='red', linestyle='--')  # Customize the line color and style


# plt.tight_layout()
# plt.savefig(f"gpu_power_usage.png")
# plt.close()

# df1 = get_metric(data, "gpu_usage", start_at=start_at, sort_by="time")
# df1["epoch"] = epochs
# sns.set_theme(rc={'figure.figsize': (19.7, 8.27)})
# sns.lineplot(data=df1, x="time", y="value", color=color)
# # plt.xticks(df1["time"], ["No" if not o else "Yes" for o in is_outlier], rotation=90)
# plt.title("gpu_usage")
# plt.tight_layout()
# plt.savefig(f"gpu_usage.png")
# plt.close()

# df1 = get_metric(data, "Gpu_power_nvidia", start_at=start_at, sort_by="time")
# df1["epoch"] = epochs
# sns.set_theme(rc={'figure.figsize': (19.7, 8.27)})
# sns.lineplot(data=df1, x="time", y="value", color=color)
# # plt.xticks(df1["time"], ["No" if not o else "Yes" for o in is_outlier], rotation=90)
# plt.title("Gpu_power_nvidia")
# for position in df1[is_outlier]["time"]:
#     plt.axvline(x=position, color='red', linestyle='--')  # Customize the line color and style


# plt.tight_layout()
# plt.savefig(f"Gpu_power_nvidia.png")
# plt.close()


# df1 = get_metric(data, "Gpu_energy_nvidia", start_at=start_at, sort_by="time")
# df1["epoch"] = epochs
# sns.set_theme(rc={'figure.figsize': (19.7, 8.27)})
# sns.lineplot(data=df1, x="time", y="value", color=color)
# # plt.xticks(df1["time"], ["No" if not o else "Yes" for o in is_outlier], rotation=90)
# plt.title("Gpu_energy_nvidia")
# for position in df1[is_outlier]["time"]:
#     plt.axvline(x=position, color='red', linestyle='--')  # Customize the line color and style


# plt.tight_layout()
# plt.savefig(f"Gpu_energy_nvidia.png")
# plt.close()


# df1 = get_metric(data, "Gpu_usage_nvidia", start_at=start_at, sort_by="time")
# df1["epoch"] = epochs
# df1["value"] = df1["value"].diff().fillna(0.0)
# sns.set_theme(rc={'figure.figsize': (19.7, 8.27)})
# sns.lineplot(data=df1, x="time", y="value", color=color)
# # plt.xticks(df1["time"], ["No" if not o else "Yes" for o in is_outlier], rotation=90)
# plt.title("Gpu_usage_nvidia")
# for position in df1[is_outlier]["time"]:
#     plt.axvline(x=position, color='red', linestyle='--')  # Customize the line color and style


# plt.tight_layout()
# plt.savefig(f"Gpu_usage_nvidia.png")
# plt.close()
