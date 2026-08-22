# AD 数据集准备：分层抽样（每细胞类型≤100）+ Geneformer 输入
import scanpy as sc
import numpy as np
import os

ad = sc.read_h5ad('data_raw/atopic_dermatitis_2026.h5ad')
print('raw:', ad.shape)

rng = np.random.default_rng(42)
keep = []
for ct, idx in ad.obs.groupby('cell_type').indices.items():
    idx = np.array(list(idx))
    if len(idx) > 100:
        idx = rng.choice(idx, 100, replace=False)
    keep.extend(idx.tolist())
ad = ad[sorted(keep)].copy()
print('subsampled:', ad.shape)
print(ad.obs['cell_type'].value_counts().to_string())
print('disease:', ad.obs['disease'].value_counts().to_dict())

ad.obs['n_counts'] = np.asarray(ad.X.sum(axis=1)).ravel()
ad.var['ensembl_id'] = ad.var_names
os.makedirs('gf_input_ad', exist_ok=True)
ad.write_h5ad('gf_input_ad/ad_subset.h5ad')
print('saved, n =', ad.n_obs)
