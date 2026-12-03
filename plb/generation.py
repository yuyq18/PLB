"""Independent catalog-group beam searches followed by a joint top-k merge."""

import numpy as np
import torch
from transformers import LogitsProcessor, LogitsProcessorList


class CatalogConstraint(LogitsProcessor):
    def __init__(self, catalog, backbone, batch_size, num_beams, input_length):
        self.roots = []
        self.backbone = backbone
        self.batch_size = batch_size
        self.num_beams = num_beams
        self.input_length = input_length
        self.eos_id = catalog.eos_id
        for group in catalog.group_ids:
            root = {}
            for item, code in catalog.codes.items():
                if catalog.groups[item] != group:
                    continue
                sequence = list(code) + [catalog.eos_id]
                if backbone == 't5':
                    sequence.insert(0, catalog.pad_id)
                node = root
                for token in sequence:
                    node = node.setdefault(token, {})
            self.roots.append(root)

    def __call__(self, input_ids, scores):
        rows = input_ids.detach().cpu().tolist()
        mask = np.full(tuple(scores.shape), -np.inf, dtype=np.float32)
        for row, sequence in enumerate(rows):
            group_slot = row // (self.batch_size * self.num_beams)
            prefix = sequence if self.backbone == 't5' else sequence[self.input_length:]
            node = self.roots[group_slot]
            for token in prefix:
                node = node[token]
            mask[row, list(node) or [self.eos_id]] = 0
        return scores + torch.from_numpy(mask).to(device=scores.device, dtype=scores.dtype)


@torch.no_grad()
def recommend(model, catalog, backbone, input_ids, attention_mask, num_beams=20):
    """Allocate K beams to every catalog group; return the best K joint scores.

    Only histories and the public item catalog enter generation. Held-out target
    items and target groups are used later to compute metrics.
    """
    batch_size = input_ids.shape[0]
    group_count = len(catalog.group_ids)
    processor = CatalogConstraint(catalog, backbone, batch_size, num_beams, input_ids.shape[1])
    output = model.generate(
        input_ids=input_ids.repeat(group_count, 1),
        attention_mask=attention_mask.repeat(group_count, 1),
        num_beams=num_beams, num_return_sequences=num_beams,
        max_new_tokens=catalog.code_length + int(backbone == 't5'),
        logits_processor=LogitsProcessorList([processor]),
        output_scores=True, return_dict_in_generate=True, early_stopping=True, use_cache=True,
        pad_token_id=catalog.eos_id,
    )
    sequences = output.sequences.reshape(group_count, batch_size, num_beams, -1)
    scores = output.sequences_scores.reshape(group_count, batch_size, num_beams)
    sequences = sequences.permute(1, 0, 2, 3).reshape(batch_size, group_count * num_beams, -1)
    scores = scores.permute(1, 0, 2).reshape(batch_size, group_count * num_beams)
    scores, indices = scores.topk(num_beams, dim=1)
    sequences = sequences.gather(1, indices.unsqueeze(-1).expand(-1, -1, sequences.shape[-1]))
    codes = sequences[:, :, 1:1 + catalog.code_length] if backbone == 't5' else sequences[:, :, -catalog.code_length:]
    return codes, scores
