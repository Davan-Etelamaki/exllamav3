"""CPU routing proof: QSA sparse_attend must never call the fp16 union kernel or the
int-format get_qkv arm for packed sibling classes (nvfp4/fp8). Real classes, __new__
(no device alloc), CPU tensors, kernels monkeypatched to record (name, k-dtype, kv_format)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import exllamav3.modules.qsa_indexer as qi
import exllamav3.modules.attention_fn.qsa_triton as qt
from exllamav3.cache.quant import CacheLayer_quant
from exllamav3.cache.nvfp4 import CacheLayer_nvfp4
from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.cache.qsa import CacheLayer_qsa_nvfp4

calls = []
qt.qsa_union_eligible = lambda *a: True
def fake_union(q, k, v, *a, **kw): calls.append(("union", str(k.dtype))); return torch.zeros(q.shape[0], q.shape[1], q.shape[2], kw["out"].shape[-1], dtype=torch.half)
def fake_rows(q, k, v, idx, scale, *a, **kw): calls.append(("rows", str(k.dtype), kw.get("kv_format"))); return torch.zeros(q.shape)
qt.qsa_sparse_attend_union = fake_union
qt.qsa_sparse_attend_rows = fake_rows

class FakeIdx(qi.QSAIndexer):
    def __init__(self, lsa=False):
        self.block_topk = 4; self.compress_ratio = 1; self.head_dim = 64; self._lsa = lsa; self.n_heads = 4; self.head_dim = 64
    def _select_rows(self, *a, **k): return torch.zeros(8, 4, dtype=torch.int32), torch.zeros(8, dtype=torch.int32), None
    def _lsa_arm(self, n): return self._lsa
    def select_indices_paged(self, layer, q_idx, bt, cs): return torch.zeros(q_idx.shape[0], self.block_topk, dtype=torch.long)

def make(cls, kdtype, hdim):
    L = cls.__new__(cls)
    L.k = torch.zeros(2,4,2,hdim, dtype=kdtype); L.v = L.k.clone()
    L.ks = torch.zeros(2,4,2,hdim//2, dtype=torch.uint8); L.vs = L.ks.clone()
    L.pooled = torch.zeros(8,1,64); L.qk = getattr(L,"qk",None)
    return L

class FakeIdxInt(FakeIdx):
    pass
def int_get_qkv(self): return (torch.zeros(2,4,2,64,dtype=torch.uint8), None,)*2 + (None, None)
CacheLayer_quant.get_qkv = int_get_qkv
CacheLayer_nvfp4.get_qkv = lambda self: None   # verbatim real behavior (nvfp4.py)

a = type("A",(),{"num_kv_heads":2,"num_q_heads":4,"head_dim":64,"sm_scale":0.1})()
q = torch.zeros(1,8,4,64, dtype=torch.half); q_idx = torch.zeros(8,64)
bt = torch.zeros(1,16,dtype=torch.int32); cs = torch.tensor([100])

def run(name, layer, lsa=False):
    calls.clear()
    try: qi.QSAIndexer.sparse_attend(FakeIdx(lsa), layer, a, q, q_idx, bt, cs)
    except Exception as e: calls.append(("RAISED", type(e).__name__, str(e)[:60]))
    print(f"{name:12s} -> {calls}")
    return list(calls)

nv = make(CacheLayer_qsa_nvfp4, torch.uint8, 32)
i4 = make(CacheLayer_quant, torch.uint8, 64)
f16 = make(CacheLayer_fp16, torch.half, 64)
r = {}
r["nvfp4"] = run("nvfp4", nv)
r["nvfp4_lsa"] = run("nvfp4+lsa", nv, lsa=True)
r["int4"] = run("int4", i4)
r["fp16"] = run("fp16", r16 := f16)
# assertions = the fence (RED must fire, so a GREEN here means the measurement ran)
ok = (r["nvfp4"] == [("rows","torch.uint8","nvfp4")]
      and r["nvfp4_lsa"] == [("rows","torch.uint8","nvfp4")]
      and r["int4"] == [("rows","torch.uint8","int")]
      and r["fp16"][0][0] == "union" and not any(c[0]=="RAISED" for c in r.values()))
print("PROOF:", "GREEN" if ok else "RED", "| nvfp4 never union, never None-unpack:", ok)
sys.exit(0 if ok else 1)
