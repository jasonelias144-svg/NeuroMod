"""Compare each PyTorch port with the archived NumPy forward code on identical inputs."""
import argparse
import dataclasses
import hashlib
import io
import json
from pathlib import Path
import sys
import numpy as np
import torch
from fixtures import fixtures

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'neuromod2/src/neuromod2'))
sys.path.insert(0, str(ROOT/'reference/python/v144.0.0'))
from judan import Edition, MissingExpert, Coder
from golden_jubilee_unified_transformer_sim import GoldenJubileeUnifiedTransformer, GoldenUnifiedBlock, build_rope_cache
from deepseek_shared_moe_mtp_sim import MTPHeadModule


class NativeRows:
    def __init__(self, indices, values):
        self.rows = dict(zip(indices.tolist(),values))
    def __getitem__(self, i):
        return self.rows[i]


def native(patch,stage):
    model = GoldenJubileeUnifiedTransformer.__new__(GoldenJubileeUnifiedTransformer)
    meta = patch['meta'] if stage else [512,192,8,48,256,256,95,2,12,2,192,16,50]
    model.d_model,model.n_heads,model.d_latent = map(int,meta[1:4])
    model.n_routed_experts,model.top_k = map(int,meta[6:8])
    model.head_dim = model.d_model//model.n_heads
    model.aux_loss_coef = float(patch['coefs'][0]) if stage else .08
    model.cos_cache,model.sin_cache = build_rope_cache(int(meta[11]),model.head_dim)
    model.W_tok,model.W_lm,model.rms_final_g = (patch[k] for k in ('W_tok','W_lm','rms_final_g'))
    model.blocks=[]
    for i in range(int(meta[8])):
        values={}
        for f in dataclasses.fields(GoldenUnifiedBlock):
            key=f'b{i}_{f.name}'
            if f.name in ('W_gate','W_up','W_down'):
                values[f.name]=NativeRows(patch[key+'__idx'],patch[key+'__val'])
            else:
                values[f.name]=patch[key]
        model.blocks.append(GoldenUnifiedBlock(**values))
    model.mtp_heads=[MTPHeadModule(**{f.name:patch[f'm{i}_{f.name}'] for f in dataclasses.fields(MTPHeadModule)})
                     for i in range(int(meta[9]))]
    return model


def verify_stage(stage, all_tokens):
    e=Edition(ROOT,stage)
    m=e.transformer()
    with e.arrays(next(n for n in e.inventory if n.endswith('sparse_patch.npz'))) as p:
        ref=native(p,stage)
    worst=0.
    disagreements=[]
    counts={'one_token':[0,0], 'multiple_tokens':[0,0]}
    probes=[[i] for i in (range(512) if all_tokens else range(0,512,31))]
    # Multiple positions exercise the mask and rotary phases. Repeats include
    # supported sequences even in editions with few available expert rows.
    probes += [[i,i] for i in range(0,512,17)] + [[1,2,3],[5,7],[48,49],[41,42,43]]
    probes += [[0]*17, [1]*20, [i % 5 for i in range(19)]]
    for ids in probes:
        native_missing = None
        try:
            logits,aux,_=ref.forward(np.array(ids))
        except KeyError as err:
            native_missing=int(err.args[0])
        try:
            pred,paux=m(torch.tensor(ids))
        except MissingExpert as err:
            assert err.expert == native_missing,(stage,ids,err,native_missing)
            counts['one_token' if len(ids)==1 else 'multiple_tokens'][1]+=1
            continue
        assert native_missing is None
        counts['one_token' if len(ids)==1 else 'multiple_tokens'][0]+=1
        assert len(aux)==len(paux)
        for output,(a,b) in enumerate(zip([logits,*aux],[pred,*paux])):
            actual=b.detach().numpy()
            worst=max(worst,float(np.abs(a-actual).max()))
            np.testing.assert_allclose(actual,a,atol=2e-4,rtol=2e-4)
            for pos in np.flatnonzero(actual.argmax(-1) != a.argmax(-1)):
                first, second = int(a[pos].argmax()), int(actual[pos].argmax())
                gap = float(a[pos,first]-a[pos,second])
                max_error = float(np.abs(actual[pos]-a[pos]).max())
                assert gap <= 2*max_error, (stage,ids,pos,first,second,gap,max_error)
                disagreements.append({'input_ids':ids,'position':int(pos),'output':output,
                                      'numpy':first,'torch':second,'reference_logit_gap':gap,'max_error':max_error})
    heads={}
    for num in range(87,87+stage):
        head=e.head(num)
        x,y=fixtures(num)
        result=head(torch.from_numpy(x)).detach().numpy()
        name=next(n for n in e.inventory if Path(n).name.startswith(f'inside_r{num-86:02}_') and n.endswith('.npz'))
        with e.arrays(name) as w:
            expected=np.tanh(x@w['W1']+w['b1'])@w['W2']+w['b2']
        np.testing.assert_allclose(result,expected,atol=2e-5,rtol=2e-5)
        np.testing.assert_array_equal(result.argmax(1),expected.argmax(1))
        heads[num]={'correct':int((result.argmax(1)==y).sum()),'items':len(y),'parameters':sum(p.numel() for p in head.parameters())}
    return {'stage':stage,'routed_experts':ref.n_routed_experts,'available_transformer_parameters':sum(p.numel() for p in m.parameters()),
            'available_head_parameters':sum(h['parameters'] for h in heads.values()),'heads':heads,
            'coverage_supported_abstained':counts,'greedy_disagreements':disagreements,'maximum_absolute_logit_difference':worst}


def verify_coder():
    # A miniature parent makes it possible to check algebra without claiming
    # to have restored the unavailable historical coder.
    from importlib.util import module_from_spec,spec_from_file_location
    sys.path.insert(0,str(ROOT/'reference/python/judan/r06'))
    e=Edition(ROOT,6)
    original=ROOT/'reference/python/judan/r06/experiments/judan_developmental/reconstruct_judan_coder_r06.py'
    spec=spec_from_file_location('reference_coder',original)
    mod=module_from_spec(spec);spec.loader.exec_module(mod)
    rng=np.random.default_rng(171)
    shapes={'E':(8,48),'W1':(576,7),'b1':(7,), 'W2':(7,7),'b2':(7,),'W_out':(7,8),'b_out':(8,)}
    ds={'W1_new':(576,2),'b1_new':(2,),'W2_right':(7,2),'W2_bottom':(2,9),'b2_new':(2,),'W_out_new':(2,8),
        'W_gate_in':(576,3),'b_gate_in':(3,),'W_val_in':(576,3),'b_val_in':(3,),
        'W_gate_out':(3,9),'b_gate_out':(9,),'gamma_hw':(9,)}
    def random(shapes):
        return {k:rng.normal(0,.1,sh).astype('float32') for k,sh in shapes.items()}
    base,delta=random(shapes),random(ds)
    delta['old_h']=np.array([7])
    ids=rng.integers(0,8,(5,12))
    def packed(data):
        stream=io.BytesIO();np.savez(stream,**data);stream.seek(0);return stream
    native_out=mod.load_and_forward(packed(base),packed(delta),ids)
    actual=Coder(base,delta)(torch.from_numpy(ids)).detach().numpy()
    np.testing.assert_allclose(actual,native_out,rtol=3e-5,atol=3e-5)
    with e.arrays(next(n for n in e.inventory if n.endswith('coder_r06_neurogenic_delta.npz'))) as real:
        try: Coder(base,real)
        except ValueError: pass
        else: raise AssertionError('Incorrect parent accepted')
    return {'kind':'synthetic parent and delta','rows':len(ids),'maximum_absolute_logit_difference':float(abs(native_out-actual).max())}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--all-tokens',action='store_true')
    p.add_argument('--stage',type=int,choices=range(7))
    args=p.parse_args()
    torch.set_num_threads(1)
    with torch.inference_mode():
        stages=range(7) if args.stage is None else [args.stage]
        print(json.dumps({'stages':[verify_stage(i,args.all_tokens) for i in stages],'coder':verify_coder()},indent=2))
