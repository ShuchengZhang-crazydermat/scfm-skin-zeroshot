# 分辨率扫描 + 粗粒度谱系指标
# 用法: py metrics_scan.py <ts|pso|ad>
import glob, re, sys, collections
import numpy as np
import scanpy as sc
import anndata as ad_ann
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

DS = sys.argv[1]
CFG = {
    'ts':  dict(tok='gf_tokens.npz',      v1='embs',        v2='embs_v2',    h5ad='gf_input/skin_subset.h5ad'),
    'pso': dict(tok='gf_tokens_pso_v2.npz', v1='embs_pso_v1', v2='embs_pso_v2', h5ad='gf_input_pso/pso_subset.h5ad'),
    'ad':  dict(tok='gf_tokens_ad_v2.npz',  v1='embs_ad_v1',  v2='embs_ad_v2',  h5ad='gf_input_ad/ad_subset.h5ad'),
}[DS]

# 粗粒度谱系映射（初版，待皮肤科医师核对）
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
    for group, keys in RULES:
        if any(k in c for k in keys):
            return group
    return 'other:' + ct

def merge_emb(embdir, nn, ts_v1_npy=False):
    if ts_v1_npy:
        # 健康皮肤 V1 用的是旧格式 emb_*.npy（未排序）
        parts = [np.load(f) for f in sorted(glob.glob(embdir + '/emb_*.npy'), key=lambda p: int(re.search(r'emb_(\d+)_', p).group(1)))]
        return np.vstack(parts)
    order = np.load(embdir + '/order.npy')
    parts_cls, parts_mean, dim = [], [], None
    for f in sorted(glob.glob(embdir + '/emb_*.npz'), key=lambda p: int(re.search(r'emb_(\d+)_', p).group(1))):
        z = np.load(f)
        parts_cls.append(z['cls']); parts_mean.append(z['mean'])
        dim = z['cls'].shape[1]
    cls_all = np.zeros((nn, dim), dtype=np.float32); mean_all = np.zeros((nn, dim), dtype=np.float32)
    cls_all[order] = np.vstack(parts_cls); mean_all[order] = np.vstack(parts_mean)
    return cls_all, mean_all

d = np.load(CFG['tok'], allow_pickle=True)
labels = d['labels']
n = len(labels)

if DS == 'ts':
    v1_mean = merge_emb(CFG['v1'], n, ts_v1_npy=True)
    v2_cls, v2_mean = merge_emb(CFG['v2'], n)
else:
    v1_cls, v1_mean = merge_emb(CFG['v1'], n)
    v2_cls, v2_mean = merge_emb(CFG['v2'], n)

# 过滤稀有类型
cnt = collections.Counter(labels)
mask = np.array([cnt[l] >= 10 for l in labels])
lab_f = labels[mask]
coarse_f = np.array([coarse(l) for l in lab_f])
print('数据集 %s | 细胞 %d/%d | 细粒度 %d 类 | 粗粒度 %d 类' % (
    DS, mask.sum(), n, len(set(lab_f)), len(set(coarse_f))))
print('粗粒度分布:', dict(collections.Counter(coarse_f)))

# PCA 基线
ad_raw = sc.read_h5ad(CFG['h5ad'])
ad_raw = ad_raw[mask].copy()
sc.pp.normalize_total(ad_raw, target_sum=1e4)
sc.pp.log1p(ad_raw)
sc.pp.highly_variable_genes(ad_raw, n_top_genes=3000)
ad_hvg = ad_raw[:, ad_raw.var['highly_variable']].copy()
sc.pp.scale(ad_hvg, max_value=10)
sc.tl.pca(ad_hvg, n_comps=50)
pca = ad_hvg.obsm['X_pca']

def scan(emb, labels):
    a = ad_ann.AnnData(emb)
    sc.pp.neighbors(a, n_neighbors=15, use_rep='X')
    rows = {}
    for res in [0.2, 0.5, 1.0, 2.0]:
        sc.tl.leiden(a, resolution=res, key_added='L')
        pred = a.obs['L'].values
        rows[res] = (adjusted_rand_score(labels, pred), normalized_mutual_info_score(labels, pred))
    return rows

embs = {'V1-10M mean': v1_mean[mask], 'V2-104M CLS': v2_cls[mask], 'V2-104M mean': v2_mean[mask], 'PCA': pca}
out_rows = []
for name, E in embs.items():
    fine = scan(E, lab_f)
    crs = scan(E, coarse_f)
    for res in [0.2, 0.5, 1.0, 2.0]:
        out_rows.append(dict(dataset=DS, embedding=name, resolution=res,
                             fine_ARI=round(fine[res][0], 3), fine_NMI=round(fine[res][1], 3),
                             coarse_ARI=round(crs[res][0], 3), coarse_NMI=round(crs[res][1], 3)))
    bf = max(fine.items(), key=lambda kv: kv[1][0])
    bc = max(crs.items(), key=lambda kv: kv[1][0])
    print('%-14s 细粒度最佳 ARI=%.3f@res%.1f | 粗粒度最佳 ARI=%.3f@res%.1f' % (name, bf[1][0], bf[0], bc[1][0], bc[0]))

df = pd.DataFrame(out_rows)
df.to_csv('metrics_scan_%s.csv' % DS, index=False)
print('saved metrics_scan_%s.csv' % DS)
