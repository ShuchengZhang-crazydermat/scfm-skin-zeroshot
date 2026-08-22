# 通用嵌入提取：py embed_any.py <tokens_npz> <model_dir> <outdir> <start> <end>
# start/end 指按序列长度排序后的位置；顺序文件存 <outdir>/order.npy
import sys, time, os, re
import numpy as np
import torch
from transformers import BertForMaskedLM

tok_file, model_dir, outdir = sys.argv[1], sys.argv[2], sys.argv[3]
start, end = int(sys.argv[4]), int(sys.argv[5])
out = '%s/emb_%d_%d.npz' % (outdir, start, end)
os.makedirs(outdir, exist_ok=True)
if os.path.exists(out + '.done'):
    print('skip existing', out); sys.exit(0)

d = np.load(tok_file, allow_pickle=True)
seqs, lens = d['seqs'], d['lens']
order_path = '%s/order.npy' % outdir
if os.path.exists(order_path):
    order = np.load(order_path)
else:
    order = np.argsort(lens, kind='stable')
    np.save(order_path, order)
idx = order[start:end]
sub_seqs, sub_lens = seqs[idx], lens[idx]

torch.set_num_threads(os.cpu_count())
model = BertForMaskedLM.from_pretrained(model_dir)
model.eval()

t0 = time.time()
cls_list, mean_list = [], []
B = 8
with torch.no_grad():
    for i in range(0, len(idx), B):
        bs = sub_seqs[i:i+B]
        bl = int(sub_lens[i:i+B].max())
        batch = torch.tensor(bs[:, :bl], dtype=torch.long)
        mask = (batch != 0).long()
        h = model.bert(input_ids=batch, attention_mask=mask).last_hidden_state
        cls_list.append(h[:, 0, :].numpy())
        m = mask.clone().float(); m[:, 0] = 0
        mm = m.unsqueeze(-1)
        mean_list.append(((h * mm).sum(1) / mm.sum(1).clamp(min=1)).numpy())
np.savez(out, cls=np.vstack(cls_list), mean=np.vstack(mean_list))
open(out + '.done', 'w').write('ok')
dt = time.time() - t0
print('chunk %d-%d done in %.1fs (%.2fs/cell)' % (start, end, dt, dt/(end-start)))
