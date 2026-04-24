import os
import pandas as pd
import matplotlib.pyplot as plt

# 统一更细的线条配置（适合论文图）
plt.rcParams.update({
    'font.size': 24,
    'axes.titlesize': 24,
    'axes.labelsize': 24,
    'xtick.labelsize': 22,
    'ytick.labelsize': 22,
    'legend.fontsize': 20,
    'lines.linewidth': 3,       # 线条更细
    'lines.markersize': 1,      # 点更小
    'axes.linewidth': 1.5,      # 坐标轴线细
    # 'savefig.dpi': 300,
})

# 设置实验前缀、颜色和 marker
prefixes = ['0', '0.1', '0.5']
colors = ['C0', 'C1', 'C2']
markers = ['o', 's', 'D']

# 创建左右子图
fig, (ax_auc, ax_id) = plt.subplots(1, 2, figsize=(16, 6))

# 绘制 AUC 曲线
for prefix, color, marker in zip(prefixes, colors, markers):
    auc_file = f"{prefix}_h_s_auc.csv"
    if os.path.exists(auc_file):
        df = pd.read_csv(auc_file)
        ax_auc.plot(df['Step'], df['Value'], label=f"{prefix}", color=color, marker=marker)
    else:
        print(f"缺少文件：{auc_file}")

ax_auc.set_xlabel("Step")
ax_auc.set_ylabel("AUC")
ax_auc.grid(True, linestyle='--', linewidth=1, alpha=0.3)

# 绘制 ID ACC 曲线
for prefix, color, marker in zip(prefixes, colors, markers):
    id_file = f"{prefix}_h_s_id.csv"
    if os.path.exists(id_file):
        df = pd.read_csv(id_file)
        ax_id.plot(df['Step'], df['Value'], label=f"{prefix}", color=color, marker=marker)
    else:
        print(f"缺少文件：{id_file}")

ax_id.set_xlabel("Step")
ax_id.set_ylabel("ID ACC")
ax_id.grid(True, linestyle='--', linewidth=1, alpha=0.3)

# 布局与导出
plt.legend()
plt.tight_layout()
plt.savefig("aaai_side_by_side_thin.pdf")
plt.show()
