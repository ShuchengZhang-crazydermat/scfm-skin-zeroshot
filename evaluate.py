# 预实验步骤4：零样本评估 — Geneformer嵌入 vs 传统PCA基线
# 指标：Leiden聚类与真实细胞类型的 ARI / NMI；UMAP 可视化
import glob
import numpy as np
import scanpy as sc
import anndata as ad_ann
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

d = np.load('gf_tokens.npz', allow_pickle=True)
labels = d['labels']
n = len(labels)

# 合并嵌入
chunks = []
for f in sorted(glob.glob('embs/emb_*.npy'), key=lambda p: int(p.split('_')[1])):
    chunks.append(np.load(f))
E = np.vstack(chunks)
assert E.shape[0] == n, (E.shape, n)

# 过滤掉稀有类型（<10个细胞）以保证聚类评估稳定
import collections
cnt = collections.Counter(labels)
keep_mask = np.array([cnt[l] >= 10 for l in labels])
E_f, lab_f = E[keep_mask], labels[keep_mask]
print('评估细胞数: %d / %d（去掉 %d 个稀有类型）' % (len(lab_f), n, n - len(lab_f)))

def leiden_ari_nmi(emb, labels, res=1.0):
    a = ad_ann.AnnData(emb)
    sc.pp.neighbors(a, n_neighbors=15, use_rep='X')
    sc.tl.leiden(a, resolution=res, key_added='leiden')
    pred = a.obs['leiden'].values
    return (adjusted_rand_score(labels, pred),
            normalized_mutual_info_score(labels, pred)), a

# 1) Geneformer 零样本嵌入
(ari_gf, nmi_gf), a_gf = leiden_ari_nmi(E_f, lab_f)
print('Geneformer V1-10M 零样本: ARI=%.3f  NMI=%.3f' % (ari_gf, nmi_gf))

# 2) 传统基线：log1p + HVG + PCA
ad_raw = sc.read_h5ad('gf_input/skin_subset.h5ad')
ad_raw = ad_raw[keep_mask].copy()
sc.pp.normalize_total(ad_raw, target_sum=1e4)
sc.pp.log1p(ad_raw)
sc.pp.highly_variable_genes(ad_raw, n_top_genes=3000)
ad_hvg = ad_raw[:, ad_raw.var['highly_variable']].copy()
sc.pp.scale(ad_hvg, max_value=10)
sc.tl.pca(ad_hvg, n_comps=50)
(ari_pca, nmi_pca), a_pca = leiden_ari_nmi(ad_hvg.obsm['X_pca'], lab_f)
print('传统PCA基线:          ARI=%.3f  NMI=%.3f' % (ari_pca, nmi_pca))

# 3) UMAP 图
sc.tl.umap(a_gf); sc.tl.umap(a_pca)
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
sc.pl.umap(a_gf, color='cell_type' if 'cell_type' in a_gf.obs else None, show=False, ax=axes[0])
a_gf.obs['cell_type'] = lab_f
a_pca.obs['cell_type'] = lab_f
plt.close()
fig, axes = plt.subplots(1, 2, figsize=(18, 8))
sc.pl.umap(a_gf, color='cell_type', show=False, ax=axes[0], legend_fontsize=7,
           title='Geneformer zero-shot (ARI=%.2f)' % ari_gf)
sc.pl.umap(a_pca, color='cell_type', show=False, ax=axes[1], legend_fontsize=7,
           title='PCA baseline (ARI=%.2f)' % ari_pca)
fig.savefig('pilot_umap.png', bbox_inches='tight', dpi=150)
print('saved pilot_umap.png')
