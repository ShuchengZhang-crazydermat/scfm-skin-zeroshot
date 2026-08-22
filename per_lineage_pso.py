# 银屑病粗粒度：逐谱系 F1 分解（V2-104M CLS vs V2-104M mean vs PCA）
# 用匈牙利算法把 Leiden 簇匹配到谱系标签，算每谱系的 F1（5 种子均值）
import glob, re, collections
import numpy as np
import scanpy as sc
import anndata as ad_ann
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
from scipy.optimize import linear_sum_assignment

RULES = [
    ('lymphoid_T_NK_ILC', ['t cell', 'cd8', 'cd4', 'regulatory t', 'natural killer', 'nk t', 'innate lymphoid', 'helper t', 'cytotoxic t']),
    ('B_plasma', ['plasma', 'b cell', 'plasmablast', 'iga', 'igg']),
    ('myeloid', ['macrophage', 'monocyte', 'dendritic', 'langerhans']),
    ('granulocyte', ['neutrophil', 'mast', 'basophil', 'eosinophil']),
    ('keratinocyte_epithelial', ['keratinocyte', 'spinous', 'granular', 'basal cell', 'suprabasal', 'sebocyte', 'sebaceous', 'sweat', 'hair follicular', 'epithelial', 'keratocyte']),
    ('fibroblast', ['fibroblast']),
    ('endothelial', ['endothelial']),
    ('mural', ['pericyte', 'smooth muscle', 'muscle']),
    ('neural_crest', ['melanocyte', 'schwann']),
    ('erythrocyte', ['erythrocyte']),
]
def coarse(ct):
    c = ct.lower()
    for g, keys in RULES:
        if any(k in c for k in keys):
            return g
    return 'other'

d = np.load('gf_tokens_pso_v2.npz', allow_pickle=True)
labels = d['labels']
n = len(labels)
order = np.load('embs_pso_v2/order.npy')
pc, pm = [], []
for f in sorted(glob.glob('embs_pso_v2/emb_*.npz'), key=lambda p: int(re.search(r'emb_(\d+)_', p).group(1))):
    z = np.load(f)
    pc.append(z['cls']); pm.append(z['mean'])
cls_all = np.zeros((n, pc[0].shape[1]), np.float32); mean_all = np.zeros_like(cls_all)
cls_all[order] = np.vstack(pc); mean_all[order] = np.vstack(pm)

cnt = collections.Counter(labels)
mask = np.array([cnt[l] >= 10 for l in labels])
coarse_f = np.array([coarse(l) for l in labels[mask]])

# PCA
ad_raw = sc.read_h5ad('gf_input_pso/pso_subset.h5ad')
ad_raw = ad_raw[mask].copy()
sc.pp.normalize_total(ad_raw, target_sum=1e4); sc.pp.log1p(ad_raw)
sc.pp.highly_variable_genes(ad_raw, n_top_genes=3000)
ad_hvg = ad_raw[:, ad_raw.var['highly_variable']].copy()
sc.pp.scale(ad_hvg, max_value=10); sc.tl.pca(ad_hvg, n_comps=50)

embs = {'V2-104M CLS': cls_all[mask], 'V2-104M mean': mean_all[mask], 'PCA': ad_hvg.obsm['X_pca']}
lineages = sorted(set(coarse_f))
SEEDS = [0, 1, 2, 3, 4]

def per_lineage_f1(E, lab, seed):
    a = ad_ann.AnnData(E)
    sc.pp.neighbors(a, n_neighbors=15, use_rep='X')
    sc.tl.leiden(a, resolution=1.0, random_state=seed, key_added='L')
    pred = np.array([int(p) for p in a.obs['L'].values])
    classes = sorted(set(lab))
    clusters = sorted(set(pred))
    c2i = {c: i for i, c in enumerate(classes)}
    k2j = {k: j for j, k in enumerate(clusters)}
    cm = np.zeros((len(classes), len(clusters)))
    for t, p in zip(lab, pred):
        cm[c2i[t], k2j[p]] += 1
    r, c = linear_sum_assignment(-cm)
    j2i = {cj: ri for ri, cj in zip(r, c)}   # 簇列 -> 真实类行
    mapped = np.array([classes[j2i[k2j[p]]] if k2j[p] in j2i else '__none__' for p in pred])
    out = {}
    for cl in classes:
        out[cl] = f1_score((lab == cl).astype(int), (mapped == cl).astype(int))
    return out

rows = []
for name, E in embs.items():
    acc = collections.defaultdict(list)
    for s in SEEDS:
        res = per_lineage_f1(E, coarse_f, s)
        for cl, v in res.items():
            acc[cl].append(v)
    for cl in lineages:
        rows.append(dict(lineage=cl, method=name, F1_mean=np.mean(acc[cl]), F1_sd=np.std(acc[cl])))
        print('%-22s %-14s F1=%.2f±%.2f' % (cl, name, np.mean(acc[cl]), np.std(acc[cl])))

pd.DataFrame(rows).to_csv('per_lineage_f1_pso.csv', index=False)
print('saved per_lineage_f1_pso.csv')
