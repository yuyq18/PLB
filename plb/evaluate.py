"""Evaluate full-catalog PLB recommendations and group fairness."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoConfig
from tqdm import tqdm

from .data import Catalog, Collator, SequenceDataset
from .generation import recommend
from .io import ROOT, read_json, set_seed, write_json
from .model import MODELS


def sample_metrics(codes, target, catalog, cutoffs):
    # Preserve catalog insertion order when several items share a semantic code.
    ranked = [item for code in codes for item in catalog.code_to_items[tuple(code)]]
    result = {}
    for cutoff in cutoffs:
        hits = [i for i, item in enumerate(ranked[:cutoff]) if item == target]
        result[f'hit@{cutoff}'] = float(bool(hits))
        result[f'ndcg@{cutoff}'] = sum(1 / math.log2(i + 2) for i in hits)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--split', choices=['valid', 'test'], default='test')
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--sample-size', type=int, default=-1)
    args = parser.parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable; use --device cpu for a small check')
    run = read_json(args.checkpoint / 'run.json')
    set_seed(run['training']['seed'])
    config = AutoConfig.from_pretrained(args.checkpoint)
    backbone = config.plb['backbone']
    catalog = Catalog(args.data_dir, config.plb['dataset'])
    if read_json(args.checkpoint / 'vocab.json') != catalog.vocab:
        parser.error('Checkpoint and dataset vocabularies differ')
    model = MODELS[backbone].from_pretrained(args.checkpoint).to(args.device).eval()
    model.config.use_cache = True
    dataset = SequenceDataset(catalog, args.split, config.plb['max_history'], args.sample_size)
    protocol = read_json(ROOT / 'configs/main.json')['evaluation']
    loader = DataLoader(dataset, batch_size=args.batch_size or protocol['batch_size'],
                        collate_fn=Collator(backbone, catalog), shuffle=False, num_workers=args.workers)
    totals, counts = {}, {group: 0 for group in catalog.group_ids}
    offset = 0
    for batch in tqdm(loader):
        codes, _ = recommend(
            model, catalog, backbone, batch['input_ids'].to(args.device),
            batch['attention_mask'].to(args.device), protocol['num_beams'],
        )
        for rows, group in zip(codes.cpu().tolist(), batch['groups'].tolist()):
            target = dataset.examples[offset][1]
            metrics = sample_metrics(rows, target, catalog, protocol['cutoffs'])
            counts[group] += 1
            for name, value in metrics.items():
                totals[name] = totals.get(name, 0.0) + value
                totals[(group, name)] = totals.get((group, name), 0.0) + value
            offset += 1
    final = {name: total / len(dataset) for name, total in totals.items() if isinstance(name, str)}
    grouped = {group: {name: totals.get((group, name), 0.0) / count if count else None
                       for name in final} for group, count in counts.items()}
    fairness = {}
    for cutoff in protocol['cutoffs']:
        recalls = [grouped[g][f'hit@{cutoff}'] for g in catalog.group_ids]
        if all(value is not None for value in recalls):
            mean = np.mean(recalls)
            fairness[f'Min@{cutoff}'] = min(recalls)
            fairness[f'CV@{cutoff}'] = float(np.std(recalls) / mean) if mean else 0.0
    result = {'final_results': final, 'group_results': grouped, 'group_counts': counts,
              'fairness': fairness, 'split': args.split, 'sample_size': len(dataset),
              'decoding': {'beams_per_group': protocol['num_beams'],
                           'total_beams': len(catalog.group_ids) * protocol['num_beams'],
                           'returned': protocol['num_beams']}}
    write_json(args.output or args.checkpoint / f'{args.split}_metrics.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
