# Figure 1（新版）：ARI 热图 —— 3 数据集 × 2 粒度 × 4 方法（固定 res=1.0，5 种子均值）
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

dfs = []
for ds, name in [('ts', 'Healthy skin'), ('pso', 'Psoriasis'), ('ad', 'Atopic dermatitis')]:
    d = pd.read_csv('seed_scan_%s.csv' % ds)
    d['ds'] = name
    dfs.append(d)
df = pd.concat(dfs)
n_map = {'Healthy skin': 'n=1,552', 'Psoriasis': 'n=1,932', 'Atopic dermatitis': 'n=2,587'}

methods = ['V1-10M mean', 'V2-104M CLS', 'V2-104M mean', 'PCA']
row_labels, vals, sds = [], [], []
for ds in ['Healthy skin', 'Psoriasis', 'Atopic dermatitis']:
    for gran, glabel in [('fine', 'Fine-grained'), ('coarse', 'Coarse lineage')]:
        sub = df[(df['ds'] == ds) & (df['granularity'] == gran)]
        vals.append([sub[sub['embedding'] == m]['ARI_mean'].values[0] for m in methods])
        sds.append([sub[sub['embedding'] == m]['ARI_sd'].values[0] for m in methods])
        row_labels.append('%s (%s)\n%s' % (ds, n_map[ds], glabel))

V = np.array(vals); S = np.array(sds)
fig, ax = plt.subplots(figsize=(8.5, 5.8))
im = ax.imshow(V, cmap='RdYlGn', vmin=0.2, vmax=0.85, aspect='auto')
ax.set_xticks(range(4)); ax.set_xticklabels(['Geneformer\nV1-10M (mean)', 'Geneformer\nV2-104M (CLS)', 'Geneformer\nV2-104M (mean)', 'Conventional\nPCA pipeline'], fontsize=10)
ax.set_yticks(range(6)); ax.set_yticklabels(row_labels, fontsize=9.5)
for i in range(6):
    best = np.argmax(V[i])
    for j in range(4):
        txt = '%.2f±%.2f' % (V[i, j], S[i, j])
        color = 'white' if V[i, j] < 0.45 else 'black'
        weight = 'bold' if j == best else 'normal'
        ax.text(j, i, txt, ha='center', va='center', fontsize=10, color=color, fontweight=weight)
        if j == best:
            ax.add_patch(plt.Rectangle((j-0.5, i-0.5), 1, 1, fill=False, edgecolor='black', lw=2))
ax.set_title('Cell-type recovery by zero-shot scFM embeddings vs conventional PCA (ARI, mean±SD, 5 seeds)', fontsize=11)
fig.colorbar(im, ax=ax, label='Adjusted Rand index', shrink=0.8)
fig.tight_layout()
fig.savefig('Figure1_ARI_heatmap.png', dpi=300, bbox_inches='tight')
print('saved Figure1_ARI_heatmap.png')
