import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# 配置画图风格
plt.rcParams.update({
    'font.size': 24,
    'axes.titlesize': 24,
    'axes.labelsize': 24,
    'xtick.labelsize': 22,
    'ytick.labelsize': 22,
    'legend.fontsize': 20,
    'axes.linewidth': 1.5,
    'savefig.dpi': 300,
})

# 实验设置
prefixes = ['0', '0.1', '0.5']
labels = ['0', '0.1', '0.5']
auc_max_values = []
id_max_values = []

# 提取最大值
for prefix in prefixes:
    auc_file = f"{prefix}_h_s_auc.csv"
    id_file = f"{prefix}_h_s_id.csv"
    
    if os.path.exists(auc_file) and os.path.exists(id_file):
        auc_df = pd.read_csv(auc_file)
        id_df = pd.read_csv(id_file)
        auc_max = auc_df['Value'].max()
        id_max = id_df['Value'].max()
        auc_max_values.append(auc_max * 100)
        id_max_values.append(id_max)
    else:
        print(f"文件缺失: {auc_file} 或 {id_file}")

# 设置柱状图位置
x = np.arange(len(prefixes))  # x轴位置
width = 0.25  # 柱宽

fig, ax = plt.subplots(figsize=(10, 6))

# 绘制柱状图
bars1 = ax.bar(x - width/2, auc_max_values, width, label='AUC', color='skyblue')
bars2 = ax.bar(x + width/2, id_max_values, width, label='ACC', color='lightcoral')

for bar in bars1 + bars2:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, height + 0.5, f"{height:.2f}",
            ha='center', va='bottom', fontsize=18)
    

# 坐标设置
ax.set_xlabel("Setting")
ax.set_ylabel("Value")
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylim(0, max(auc_max_values + id_max_values) * 1.15)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.15), ncol=2, frameon=False)

ax.grid(axis='y', linestyle='--', alpha=0.3)

plt.tight_layout()
plt.savefig("aaai_bar_max.pdf", bbox_inches='tight')
plt.show()
