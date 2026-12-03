"""The fixed semantic codes and leave-one-out splits used in the experiments."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .io import read_json


class Catalog:
    def __init__(self, data_dir, dataset):
        folder = Path(data_dir) / dataset
        self.interactions = read_json(folder / 'interactions.json')
        index = read_json(folder / 'index.json')
        self.groups = {int(item): group for item, group in read_json(folder / 'groups.json').items()}
        self.vocab = read_json(folder / 'vocab.json')
        self.pad_id, self.eos_id = self.vocab['<pad>'], self.vocab['</s>']
        self.group_ids = sorted(set(self.groups.values()))
        if self.group_ids != list(range(len(self.group_ids))):
            raise ValueError('Catalog groups must be consecutive integers starting at zero')
        self.group_token_ids = [self.vocab[f'<g_{g}>'] for g in self.group_ids]
        self.codes = {int(item): tuple(self.vocab[token] for token in code)
                      for item, code in index.items()}
        lengths = {len(code) for code in self.codes.values()}
        if len(lengths) != 1:
            raise ValueError('Item codes must have a fixed length')
        self.code_length = lengths.pop()
        self.code_to_items = defaultdict(list)
        for item, code in self.codes.items():
            if code[0] != self.group_token_ids[self.groups[item]]:
                raise ValueError(f'Group prefix disagrees with catalog group for item {item}')
            self.code_to_items[code].append(item)


class SequenceDataset(Dataset):
    def __init__(self, catalog, split, max_history=20, sample_size=-1):
        self.catalog = catalog
        self.examples = []
        for items in catalog.interactions.values():
            if split == 'train':
                positions = range(1, len(items) - 2)
            elif split == 'valid':
                positions = [len(items) - 2]
            elif split == 'test':
                positions = [len(items) - 1]
            else:
                raise ValueError(f'Unknown split: {split}')
            for position in positions:
                history = items[max(0, position - max_history):position]
                self.examples.append((history, items[position]))
        if sample_size > 0:
            chosen = np.random.choice(len(self.examples), min(sample_size, len(self.examples)), replace=False)
            self.examples = [self.examples[i] for i in chosen]

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        history, target = self.examples[index]
        return {
            'input_ids': [token for item in history for token in self.catalog.codes[item]],
            'labels': list(self.catalog.codes[target]) + [self.catalog.eos_id],
            'groups': self.catalog.groups[target],
        }


class Collator:
    def __init__(self, backbone, catalog):
        self.backbone = backbone
        self.pad_id = catalog.pad_id
        self.eos_id = catalog.eos_id

    def __call__(self, examples):
        sequences = [e['input_ids'] + ([self.eos_id] if self.backbone == 't5' else [])
                     for e in examples]
        length = max(map(len, sequences))
        ids = torch.full((len(examples), length), self.pad_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for row, sequence in enumerate(sequences):
            start = length - len(sequence) if self.backbone == 'llama' else 0
            ids[row, start:start + len(sequence)] = torch.tensor(sequence)
            mask[row, start:start + len(sequence)] = 1
        return {
            'input_ids': ids, 'attention_mask': mask,
            'labels': torch.tensor([e['labels'] for e in examples]),
            'groups': torch.tensor([e['groups'] for e in examples]),
        }
