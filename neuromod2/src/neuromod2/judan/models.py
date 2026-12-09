"""PyTorch translations of the numerically specified Judan inference components."""
import math
import numpy as np
import torch
from torch import nn


def parameter(array):
    return nn.Parameter(torch.from_numpy(np.asarray(array, dtype=np.float32).copy()))


def rms(x, gain):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5) * gain


def silu(x):
    return torch.nn.functional.silu(x.clamp(-30, 30))


def softmax(x):
    exp = (x - x.amax(-1, keepdim=True)).clamp(-60, 60).exp()
    return exp / exp.sum(-1, keepdim=True)


class MissingExpert(LookupError):
    """A selected route needs parameters absent from this checkpoint."""
    def __init__(self, layer, expert, bank):
        self.layer, self.expert, self.bank = layer, expert, bank
        super().__init__(f'layer {layer}, expert {expert}, {bank}: weights unavailable')


class DecisionHead(nn.Module):
    def __init__(self, arrays):
        super().__init__()
        self.W1, self.b1, self.W2, self.b2 = [parameter(arrays[k]) for k in ('W1','b1','W2','b2')]

    def forward(self, x):
        return (x @ self.W1 + self.b1).tanh() @ self.W2 + self.b2


class ExpertBank(nn.Module):
    def __init__(self, array, indices):
        super().__init__()
        self.weights = parameter(array)
        if len(indices) != len(array) or len(set(indices)) != len(indices):
            raise ValueError('Malformed sparse expert index')
        self.register_buffer('ids', torch.tensor(indices, dtype=torch.long))

    def row(self, layer, expert, name):
        where = (self.ids == expert).nonzero()
        if not len(where):
            raise MissingExpert(layer, expert, name)
        return self.weights[where[0, 0]]


def rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a*cos-b*sin, a*sin+b*cos), dim=-1)


class Block(nn.Module):
    def __init__(self, patch, idx):
        super().__init__()
        self.index = idx
        def get(key):
            return patch[f'b{idx}_{key}']
        for name in ('rms1_g','W_q','W_dkv','rms_kv_g','W_uk','W_uv','W_o','rms2_g',
                     'W_s_gate','W_s_up','W_s_down','W_router','b_router'):
            setattr(self,name,parameter(get(name)))
        self.banks = nn.ModuleDict({n:ExpertBank(get(n+'__val'), get(n+'__idx').tolist())
                                    for n in ('W_gate','W_up','W_down')})

    def forward(self, x, heads, top_k, cos, sin):
        length, width = x.shape
        norm = rms(x, self.rms1_g)
        kv = rms(norm @ self.W_dkv, self.rms_kv_g)
        def split(value):
            return value.reshape(length, heads, width // heads).transpose(0,1)
        q = rotate(split(norm @ self.W_q), cos, sin)
        k = rotate(split(kv @ self.W_uk), cos, sin)
        v = split(kv @ self.W_uv)
        mask = torch.full((length,length), -1e9, device=x.device, dtype=x.dtype).triu(1)
        attn = softmax(q @ k.transpose(-1,-2) / math.sqrt(width // heads) + mask)
        h = x + (attn @ v).transpose(0,1).reshape(length,width) @ self.W_o
        nx = rms(h,self.rms2_g)
        shared = (silu(nx @ self.W_s_gate) * (nx @ self.W_s_up)) @ self.W_s_down
        logits = nx @ self.W_router + self.b_router
        selected = logits.argsort(dim=-1, descending=True, stable=True)[:, :top_k]
        gates = softmax(logits.gather(-1,selected))
        routed = torch.zeros_like(h)
        for e in selected.unique(sorted=True).tolist():
            rows, slots = torch.where(selected == e)
            wg, wu, wd = (self.banks[n].row(self.index,e,n) for n in ('W_gate','W_up','W_down'))
            inp = nx[rows]
            out = (silu(inp @ wg) * (inp @ wu)) @ wd
            routed = routed.index_add(0, rows, gates[rows,slots,None]*out)
        return h + shared + routed


class SparseTransformer(nn.Module):
    """One prompt per forward pass. Returns main and auxiliary vocabulary logits."""
    def __init__(self, patch, *, prelude=False):
        super().__init__()
        if 'meta' in patch:
            m = patch['meta']
            heads, top_k, layers, mtp, context_len = (int(m[k]) for k in (2,7,8,9,11))
        elif prelude:
            # The prelude patch inherits v144 metadata. Its 12 blocks and two MTP heads are present.
            heads, top_k, layers, mtp, context_len = 8, 2, 12, 2, 16
        else:
            raise ValueError('Missing architecture metadata')
        self.heads, self.top_k, self.context_len = heads, top_k, context_len
        self.W_tok, self.W_lm, self.rms_final_g = [parameter(patch[n]) for n in ('W_tok','W_lm','rms_final_g')]
        self.blocks = nn.ModuleList([Block(patch, i) for i in range(layers)])
        self.mtp = nn.ModuleList([nn.ParameterDict({k:parameter(patch[f'm{i}_{k}']) for k in
                                  ('rms_h','W_proj','W_gate','W_up','W_down')}) for i in range(mtp)])

    def forward(self, token_ids):
        if token_ids.ndim != 1 or not 0 < token_ids.numel() <= self.context_len:
            raise ValueError(f'Expected one sequence of 1 to {self.context_len} token IDs')
        if token_ids.dtype != torch.long or torch.any(token_ids < 0) or torch.any(token_ids >= len(self.W_tok)):
            raise ValueError('Invalid input token IDs')
        x = self.W_tok[token_ids]
        half = x.shape[1] // self.heads // 2
        freq = 10000.0 ** (-torch.arange(half, device=x.device, dtype=x.dtype)/half)
        angles = torch.arange(len(x),device=x.device,dtype=x.dtype)[:,None]*freq
        cos, sin = angles.cos(), angles.sin()
        for block in self.blocks:
            x = block(x, self.heads, self.top_k, cos, sin)
        h = rms(x,self.rms_final_g)
        main = h @ self.W_lm
        auxiliary = []
        for head in self.mtp:
            v = rms(h,head['rms_h']) @ head['W_proj']
            h = h + (silu(v @ head['W_gate']) * (v @ head['W_up'])) @ head['W_down']
            auxiliary.append(h @ self.W_lm)
        return main, auxiliary


class Coder(nn.Module):
    """Archived coder topology; requires caller-supplied parent arrays. R6 accepts its observed delta."""
    def __init__(self, base, delta=None):
        super().__init__()
        self.base = nn.ParameterDict({n:parameter(base[n]) for n in ('E','W1','b1','W2','b2','W_out','b_out')})
        self.delta = None
        if delta is not None:
            if base['W1'].shape[1] != int(delta['old_h'].item()):
                raise ValueError('Coder parent has the wrong hidden width')
            self.delta = nn.ParameterDict({n:parameter(delta[n]) for n in ('W1_new','b1_new','W2_right','W2_bottom',
                    'b2_new','W_out_new','W_gate_in','b_gate_in','W_val_in','b_val_in','W_gate_out','b_gate_out','gamma_hw')})

    def forward(self, token_ids):
        b = self.base
        if token_ids.ndim != 2 or token_ids.dtype != torch.long or torch.any(token_ids<0) or torch.any(token_ids>=len(b['E'])):
            raise ValueError('Expected a batch of valid coder token sequences')
        x = b['E'][token_ids].flatten(1)
        h1 = (x @ b['W1'] + b['b1']).tanh()
        h2 = h1 + (h1 @ b['W2'] + b['b2']).tanh()
        if self.delta is None:
            return h2 @ b['W_out'] + b['b_out']
        d = self.delta
        old = h1.shape[-1]
        band = (x @ d['W1_new'] + d['b1_new']).tanh()
        band2 = band + (h1 @ d['W2_right'] + band @ d['W2_bottom'][:,old:] + d['b2_new']).tanh()
        gate = x @ d['W_gate_in'] + d['b_gate_in']
        val = x @ d['W_val_in'] + d['b_val_in']
        highway = ((gate * torch.sigmoid(gate.clamp(-30,30)) * val) @ d['W_gate_out'] + d['b_gate_out']) * d['gamma_hw']
        return (h2 + highway[:,:old]) @ b['W_out'] + (band2 + highway[:,old:]) @ d['W_out_new'] + b['b_out']
