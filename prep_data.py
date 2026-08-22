# 预实验步骤1：分层抽样 + 准备 Geneformer 输入
import scanpy as sc
import numpy as np

ad = sc.read_h5ad('tabula_sapiens_skin.h5ad')

# 只保留皮肤细胞（去掉口腔黏膜），每层细胞类型最多抽100个
ad = ad[ad.obs['tissue'] != 'buccal mucosa'].copy()
rng = np.random.default_rng(42)
keep = []
for ct, idx in ad.obs.groupby('cell_type').indices.items():
    idx = np.array(list(idx))
    if len(idx) > 100:
        idx = rng.choice(idx, 100, replace=False)
    keep.extend(idx.tolist())
ad = ad[sorted(keep)].copy()
print('subsampled:', ad.shape)
print(ad.obs['cell_type'].value_counts())

# Geneformer 要求 raw counts + n_counts 列
X = ad.X
if hasattr(X, 'toarray'):
    pass  # 保持稀疏
ad.obs['n_counts'] = np.asarray(X.sum(axis=1)).ravel()
# var 需要 ensembl_id 列
ad.var['ensembl_id'] = ad.var_names

import os
os.makedirs('gf_input', exist_ok=True)
ad.write_h5ad('gf_input/skin_subset.h5ad')
print('saved gf_input/skin_subset.h5ad, n =', ad.n_obs)
