# 通用分词器：py tokenize_any.py <h5ad> <V1|V2> <out_npz>
import pickle, sys, time
import numpy as np
import scanpy as sc

h5ad_path, version, out = sys.argv[1], sys.argv[2], sys.argv[3]
t0 = time.time()

if version == 'V1':
    td = pickle.load(open('Geneformer_repo/geneformer/gene_dictionaries_30m/token_dictionary_gc30M.pkl', 'rb'))
    md = pickle.load(open('Geneformer_repo/geneformer/gene_dictionaries_30m/gene_median_dictionary_gc30M.pkl', 'rb'))
    MAX_LEN, CLS, EOS = 2048, None, None
else:
    td = pickle.load(open('Geneformer_repo/geneformer/token_dictionary_gc104M.pkl', 'rb'))
    md = pickle.load(open('Geneformer_repo/geneformer/gene_median_dictionary_gc104M.pkl', 'rb'))
    MAX_LEN, CLS, EOS = 4096, td.get('<cls>'), td.get('<eos>')

ad = sc.read_h5ad(h5ad_path)
ensembl_ids = ad.var['ensembl_id'].values
X = ad.X.tocsr().astype(np.float64)

keep = np.array([g in td and g in md for g in ensembl_ids])
X = X[:, keep]
genes = ensembl_ids[keep]
tokens = np.array([td[g] for g in genes])
medians = np.array([md[g] for g in genes])
print(version, '| genes kept:', keep.sum(), '/', len(keep))

n = X.shape[0]
seqs = np.zeros((n, MAX_LEN), dtype=np.int32)
lens = np.zeros(n, dtype=np.int32)
for i in range(n):
    row = X.getrow(i)
    cnt = row.data
    if len(cnt) == 0:
        continue
    col = row.indices
    val = cnt / medians[col] * 10000.0 / cnt.sum()
    order = np.argsort(-val, kind='stable')[:MAX_LEN - (2 if CLS else 0)]
    tok = tokens[col[order]]
    seq = ([CLS] if CLS else []) + tok.tolist() + ([EOS] if EOS else [])
    seqs[i, :len(seq)] = seq
    lens[i] = len(seq)

extra = {'labels': ad.obs['cell_type'].values}
if 'disease' in ad.obs:
    extra['disease'] = ad.obs['disease'].values.astype(str)
np.savez_compressed(out, seqs=seqs, lens=lens, **extra)
print('done in %.1fs, cells=%d, median len=%d' % (time.time()-t0, n, np.median(lens)))
