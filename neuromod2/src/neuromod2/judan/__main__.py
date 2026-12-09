"""Plain-text entry point to recovered Judan model inference."""
import argparse
import json
from pathlib import Path
import torch
from . import Edition, MissingExpert


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.cwd(),help='checkout or extracted bundle')
    p.add_argument('--stage',type=int,choices=range(7),required=True,help='0 is the prelude')
    sub = p.add_subparsers(dest='action',required=True)
    tok = sub.add_parser('tokens',help='score one sequence of original integer BPE token IDs')
    tok.add_argument('ids',type=int,nargs='+')
    head = sub.add_parser('head',help='score a numeric feature vector')
    head.add_argument('number',type=int,choices=range(87,93))
    head.add_argument('features',nargs='+',type=float)
    export = sub.add_parser('export-state',help='save the recoverable transformer or head as a PyTorch state_dict')
    export.add_argument('destination',type=Path)
    export.add_argument('--head',type=int,choices=range(87,93))
    args = p.parse_args()
    e = Edition(args.root,args.stage)
    with torch.inference_mode():
        if args.action == 'export-state':
            model = e.transformer() if args.head is None else e.head(args.head)
            with args.destination.open('xb') as f:
                torch.save(model.state_dict(), f)
            out = {'producer':'PyTorch state_dict export','file':str(args.destination),
                   'parameters':sum(param.numel() for param in model.parameters())}
        elif args.action == 'head':
            m = e.head(args.number)
            if len(args.features) != m.W1.shape[0]:
                p.error(f'Head {args.number} expects {m.W1.shape[0]} features')
            scores = m(torch.tensor(args.features))
            out = {'producer':f'original Judan head {args.number}, PyTorch inference','class':scores.argmax().item(),'logits':scores.tolist()}
        else:
            m = e.transformer()
            try:
                scores, aux = m(torch.tensor(args.ids,dtype=torch.long))
                out = {'producer':'Judan MoE, PyTorch inference','next_token_id':scores[-1].argmax().item(),
                       'auxiliary_token_ids':[a[-1].argmax().item() for a in aux]}
            except MissingExpert as err:
                out = {'producer':'recovery loader','abstained':True,'layer':err.layer,'expert':err.expert,'bank':err.bank}
            except ValueError as err:
                p.error(str(err))
    print(json.dumps({'stage':e.label,**out}))


if __name__ == '__main__':
    main()
