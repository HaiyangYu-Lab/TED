"""Distance-PCA adaptation of Topological Evolution Dynamics."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torchvision import datasets, models, transforms


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('data','poison','benign','backdoored','output'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--ids',type=int,nargs='+',required=True)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    return p.parse_args(argv)


def inputs(args):
    transform = transforms.Compose([transforms.ToTensor(),transforms.Normalize(
        [.4914,.4822,.4465],[.2023,.1994,.2010])])
    ds = datasets.CIFAR10(args.data, train=False, transform=transform)
    pairs = torch.load(args.poison,map_location='cpu',weights_only=True)
    if len(pairs)!=len(ds) or any(tuple(row[1:])!=(0,1,y) for row,y in zip(pairs,ds.targets)):
        raise ValueError('Expected aligned (image, 0, 1, original_label) test rows')
    order = np.random.default_rng(args.seed).permutation(len(ds)).tolist()
    ids = order[:640] + [i for i in order[640:] if ds.targets[i]!=0][:128]
    clean = torch.stack([ds[i][0] for i in ids])
    poison = torch.stack([pairs[i][0] for i in ids[640:]])
    if poison.shape != clean[640:].shape or not torch.isfinite(poison).all():
        raise ValueError('Malformed inspection tensors')
    return ids, torch.cat([clean,poison]), torch.tensor([ds.targets[i] for i in ids[:512]])


def rank(x, predictions, refs):
    """Zero-based position of the first matching reference; no match gives n."""
    order = torch.cdist(x, x[refs]).argsort(1)
    neighbors = refs[order]
    valid = (predictions[neighbors] == predictions[:,None]) & (neighbors != torch.arange(len(x))[:,None])
    positions = torch.arange(len(refs)).expand_as(order)
    return positions.masked_fill(~valid, len(refs)).amin(1)


@torch.no_grad()
def extract(model, images, truth, device):
    layers = [m for m in model.modules() if isinstance(m, torch.nn.Conv2d)][:8]
    cache = {m:[] for m in layers}

    def collect(layer, _, output):
        cache[layer].append(output.flatten(1).cpu())

    hooks = [layer.register_forward_hook(collect) for layer in layers]
    try:
        pred = torch.cat([model(x.to(device)).argmax(1).cpu() for x in images.split(64)])
    finally:
        for hook in hooks:
            hook.remove()
    refs = torch.where(pred[:512]==truth)[0][:256]
    if len(refs)!=256:
        raise ValueError('Fewer than 256 correct reference predictions')
    features = torch.stack([rank(torch.cat(cache[m]),pred,refs) for m in layers],1).float().numpy()
    return features, refs, float(pred[768:].eq(0).float().mean())


def distances(reference, queries):
    scale = StandardScaler().fit(reference)
    pca = PCA(n_components=.95,svd_solver='full')
    center = pca.fit_transform(scale.transform(reference)).mean(0)
    return np.linalg.norm(pca.transform(scale.transform(queries))-center,axis=1)


def evaluate(model, images, truth, device):
    features, refs, response = extract(model,images,truth,device)
    scores = distances(features[refs.numpy()],features[512:]).astype(float)
    calibration, clean, poison = np.split(scores,3)
    cut = float(np.quantile(calibration,.95))
    labels = [0]*128 + [1]*128
    return dict(reference_offsets=refs.tolist(),scores=scores.tolist(),threshold=cut,target_rate=response,
                auc=float(roc_auc_score(labels,scores[128:])),f1=float(f1_score(labels,scores[128:]>cut)),
                tpr=float((poison>cut).mean()),fpr=float((clean>cut).mean()),gap=float(poison.mean()-clean.mean()))


def main():
    args = parse()
    if args.output.exists() or args.output.suffix!='.json':
        raise ValueError('Specify a new JSON output')
    ids,images,truth = inputs(args)
    model = models.resnet18(num_classes=10).eval().to(args.device)
    rows = []
    seen = set()
    for label,folder in enumerate((args.benign,args.backdoored)):
        for i in args.ids:
            path = folder/f'{i}.pth'
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in seen:
                raise ValueError('Repeated checkpoint bytes')
            seen.add(digest)
            model.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
            rows.append(dict(label=label,id=i,sha256=digest,**evaluate(model,images,truth,args.device)))
            print(label,i,rows[-1]['auc'],flush=True)
    summary = {k:float(np.mean([r[k] for r in rows if r['label']])) for k in ('auc','f1','tpr','fpr','target_rate')}
    summary['model_auc'] = float(roc_auc_score([r['label'] for r in rows],[r['gap'] for r in rows]))
    report = dict(seed=args.seed,indices=ids,rows=rows,summary=summary,
                  unchanged=int(images[640:768].eq(images[768:]).flatten(1).all(1).sum()))
    args.output.parent.mkdir(exist_ok=True,parents=True)
    with args.output.open('x') as out:
        json.dump(report,out,allow_nan=False)
    print(summary)


if __name__ == '__main__':
    main()
