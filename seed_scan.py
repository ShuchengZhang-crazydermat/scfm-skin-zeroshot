# 多种子敏感性分析：每个数据集×嵌入×粒度，固定 res=1.0，5 个随机种子，ARI/NMI 均值±SD
# 用法: py seed_scan.py <ts|pso|ad>
import glob, re, sys, collections
import numpy as np
import scanpy as sc
import anndata as ad_ann
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

DS = sys.argv[1]
CFG = {
    'ts':  dict(tok='gf_tokens.npz',        v1='embs',        v2='embs_v2',    h5ad='gf_input/skin_subset.h5ad', ts_v1=True),
    'pso': dict(tok='gf_tokens_pso_v2.npz', v1='embs_pso_v1', v2='embs_pso_v2', h5ad='gf_input_pso/pso_subset.h5ad', ts_v1=False),
    'ad':  dict(tok='gf_tokens_ad_v2.npz',  v1='embs_ad_v1',  v2='embs_ad_v2',  h5ad='gf_input_ad/ad_subset.h5ad', ts_v1=False),
}[DS]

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

def merge_emb(embdir, nn, ts_v1):
    if ts_v1:
        parts = [np.load(f) for f in sorted(glob.glob(embdir + '/emb_*.npy'), key=lambda p: int(re.search(r'emb_(\d+)_', p).group(1)))]
        return None, np.vstack(parts)
    order = np.load(embdir + '/order.npy')
    pc, pm, dim = [], [], None
    for f in sorted(glob.glob(embdir + '/emb_*.npz'), key=lambda p: int(re.search(r'emb_(\d+)_', p).group(1))):
        z = np.load(f)
        pc.append(z['cls']); pm.append(z['mean']); dim = z['cls'].shape[1]
    cls_all = np.zeros((nn, dim), np.float32); mean_all = np.zeros((nn, dim), np.float32)
    cls_all[order] = np.vstack(pc); mean_all[order] = np.vstack(pm)
    return cls_all, mean_all

d = np.load(CFG['tok'], allow_pickle=True)
labels = d['labels']
n = len(labels)
v1_cls, v1_mean = merge_emb(CFG['v1'], n, CFG['ts_v1'])
v2_cls, v2_mean = merge_emb(CFG['v2'], n, False)

cnt = collections.Counter(labels)
mask = np.array([cnt[l] >= 10 for l in labels])
lab_f = labels[mask]
coarse_f = np.array([coarse(l) for l in lab_f])

ad_raw = sc.read_h5ad(CFG['h5ad'])
ad_raw = ad_raw[mask].copy()
sc.pp.normalize_total(ad_raw, target_sum=1e4)
sc.pp.log1p(ad_raw)
sc.pp.highly_variable_genes(ad_raw, n_top_genes=3000)
ad_hvg = ad_raw[:, ad_raw.var['highly_variable']].copy()
sc.pp.scale(ad_hvg, max_value=10)
sc.tl.pca(ad_hvg, n_comps=50)

embs = {'V1-10M mean': v1_mean[mask], 'V2-104M CLS': v2_cls[mask], 'V2-104M mean': v2_mean[mask], 'PCA': ad_hvg.obsm['X_pca']}
SEEDS = [0, 1, 2, 3, 4]
rows = []
for name, E in embs.items():
    a = ad_ann.AnnData(E)
    sc.pp.neighbors(a, n_neighbors=15, use_rep='X')
    for gran, lab in [('fine', lab_f), ('coarse', coarse_f)]:
        aris, nmis = [], []
        for s in SEEDS:
            sc.tl.leiden(a, resolution=1.0, random_state=s, key_added='L')
            pred = a.obs['L'].values
            aris.append(adjusted_rand_score(lab, pred))
            nmis.append(normalized_mutual_info_score(lab, pred))
        rows.append(dict(dataset=DS, embedding=name, granularity=gran,
                         ARI_mean=round(np.mean(aris), 3), ARI_sd=round(np.std(aris), 3),
                         NMI_mean=round(np.mean(nmis), 3), NMI_sd=round(np.std(nmis), 3)))
        print('%s | %-14s | %-6s | ARI %.3f±%.3f | NMI %.3f±%.3f' % (
            DS, name, gran, np.mean(aris), np.std(aris), np.mean(nmis), np.std(nmis)))

pd.DataFrame(rows).to_csv('seed_scan_%s.csv' % DS, index=False)
print('saved seed_scan_%s.csv' % DS)
