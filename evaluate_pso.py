# 银屑病数据集评估：V1/V2 嵌入 + PCA 基线，ARI/NMI vs cell_type
import glob, re, collections
import numpy as np
import scanpy as sc
import anndata as ad_ann
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

d = np.load('gf_tokens_pso_v2.npz', allow_pickle=True)
labels = d['labels']
disease = d['disease']
n = len(labels)

def merge_emb(tok_npz, embdir):
    dd = np.load(tok_npz, allow_pickle=True)
    nn = len(dd['labels'])
    order = np.load('%s/order.npy' % embdir)
    dim = None
    parts_cls, parts_mean = [], []
    for f in sorted(glob.glob('%s/emb_*.npz' % embdir), key=lambda p: int(re.search(r'emb_(\d+)_', p).group(1))):
        z = np.load(f)
        parts_cls.append(z['cls']); parts_mean.append(z['mean'])
        dim = z['cls'].shape[1]
    cls_sorted = np.vstack(parts_cls); mean_sorted = np.vstack(parts_mean)
    cls_all = np.zeros((nn, dim), dtype=np.float32); mean_all = np.zeros((nn, dim), dtype=np.float32)
    cls_all[order] = cls_sorted; mean_all[order] = mean_sorted
    return cls_all, mean_all

# V1
v1_cls, v1_mean = merge_emb('gf_tokens_pso_v1.npz', 'embs_pso_v1')
# V2
v2_cls, v2_mean = merge_emb('gf_tokens_pso_v2.npz', 'embs_pso_v2')

cnt = collections.Counter(labels)
keep_mask = np.array([cnt[l] >= 10 for l in labels])
lab_f, dis_f = labels[keep_mask], disease[keep_mask]
print('评估细胞数: %d / %d' % (len(lab_f), n))

def ari_nmi(emb, labels):
    a = ad_ann.AnnData(emb)
    sc.pp.neighbors(a, n_neighbors=15, use_rep='X')
    sc.tl.leiden(a, resolution=1.0, key_added='leiden')
    pred = a.obs['leiden'].values
    return adjusted_rand_score(labels, pred), normalized_mutual_info_score(labels, pred), a

results = {}
for name, E in [('V1-10M mean', v1_mean), ('V2-104M CLS', v2_cls), ('V2-104M mean', v2_mean)]:
    ari, nmi, a = ari_nmi(E[keep_mask], lab_f)
    results[name] = (ari, nmi)
    print('%-14s ARI=%.3f  NMI=%.3f' % (name, ari, nmi))

# PCA 基线
ad_raw = sc.read_h5ad('gf_input_pso/pso_subset.h5ad')
ad_raw = ad_raw[keep_mask].copy()
sc.pp.normalize_total(ad_raw, target_sum=1e4)
sc.pp.log1p(ad_raw)
sc.pp.highly_variable_genes(ad_raw, n_top_genes=3000)
ad_hvg = ad_raw[:, ad_raw.var['highly_variable']].copy()
sc.pp.scale(ad_hvg, max_value=10)
sc.tl.pca(ad_hvg, n_comps=50)
ari_pca, nmi_pca, a_pca = ari_nmi(ad_hvg.obsm['X_pca'], lab_f)
print('%-14s ARI=%.3f  NMI=%.3f' % ('PCA baseline', ari_pca, nmi_pca))

# UMAP：最佳嵌入，左按细胞类型、右按疾病着色
best_name = max(results, key=lambda k: results[k][0])
best_E = {'V1-10M mean': v1_mean, 'V2-104M CLS': v2_cls, 'V2-104M mean': v2_mean}[best_name]
a_best = ad_ann.AnnData(best_E[keep_mask])
a_best.obs['cell_type'] = lab_f
a_best.obs['disease'] = dis_f
sc.pp.neighbors(a_best, n_neighbors=15, use_rep='X')
sc.tl.umap(a_best)
fig, axes = plt.subplots(1, 2, figsize=(18, 8))
sc.pl.umap(a_best, color='cell_type', show=False, ax=axes[0], legend_fontsize=7,
           title='Psoriasis dataset, %s zero-shot (ARI=%.2f)' % (best_name, results[best_name][0]))
sc.pl.umap(a_best, color='disease', show=False, ax=axes[1],
           title='colored by disease')
fig.savefig('pilot3_umap_psoriasis.png', bbox_inches='tight', dpi=150)
print('saved pilot3_umap_psoriasis.png | best:', best_name)
