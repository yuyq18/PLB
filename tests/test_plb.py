import math
import tempfile
import unittest
from types import SimpleNamespace

import torch
from torch.nn import functional as F
from transformers import LlamaConfig, T5Config

from plb.data import Catalog, Collator, SequenceDataset
from plb.evaluate import sample_metrics
from plb.generation import recommend
from plb.io import ROOT
from plb.model import PLBLlama, PLBT5


def tiny_model(backbone):
    if backbone == 't5':
        config = T5Config(vocab_size=12, d_model=8, d_ff=16, d_kv=4,
                          num_heads=2, num_layers=1, dropout_rate=0.0,
                          pad_token_id=0, eos_token_id=1, decoder_start_token_id=0)
    else:
        config = LlamaConfig(vocab_size=12, hidden_size=8, intermediate_size=16,
                             num_hidden_layers=1, num_attention_heads=2,
                             num_key_value_heads=2, max_position_embeddings=64,
                             pad_token_id=0, eos_token_id=1, bos_token_id=0,
                             tie_word_embeddings=True)
    config.plb = dict(group_token_ids=[3, 4], target_length=3, eta_dro=0.1,
                      erm_alpha=0.9, adaptive_bias_scale=2.0)
    return (PLBT5 if backbone == 't5' else PLBLlama)(config)


class PLBTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)

    def test_prefix_objective_matches_explicit_prefix_sum(self):
        model = tiny_model('t5').eval()
        logits = torch.randn(2, 3, 12, requires_grad=True)
        labels = torch.tensor([[3, 5, 1], [4, 6, 1]])
        groups = torch.tensor([0, 1])
        _, actual = model.balance_loss(logits, labels, groups)
        ce = F.cross_entropy(logits.transpose(1, 2), labels, reduction='none')
        prefixes = torch.stack([ce[:, :step].mean(1) for step in (1, 2, 3)], 1)
        weights = (0.1 * prefixes.detach()).exp()
        weights = weights / weights.sum(0, keepdim=True)
        expected = 0.9 * ce.mean() + 0.1 * (weights * prefixes).sum() / labels.numel()
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(model.group_step_weights, weights)
        torch.testing.assert_close(model.group_prob_running_avg, torch.full((2,), 0.5))
        torch.testing.assert_close(torch.autograd.grad(actual, logits, retain_graph=True)[0],
                                   torch.autograd.grad(expected, logits)[0])

    def test_training_bias_and_checkpoint_roundtrip(self):
        for backbone in ('t5', 'llama'):
            with self.subTest(backbone=backbone):
                model = tiny_model(backbone).train()
                inputs = torch.tensor([[3, 5], [4, 6]])
                labels = torch.tensor([[3, 5, 1], [4, 6, 1]])
                batch = dict(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                             labels=labels, groups=torch.tensor([0, 1]))
                output = model(**batch)
                self.assertIn('loss', output)
                self.assertTrue(torch.isfinite(output.loss))
                output.loss.backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
                self.assertFalse(torch.equal(model.group_prob_running_avg, torch.full((2,), 0.5)))
                model.eval()
                before = model(**batch).logits.detach()
                with tempfile.TemporaryDirectory() as folder:
                    model.save_pretrained(folder)
                    restored = type(model).from_pretrained(folder).eval()
                    torch.testing.assert_close(restored(**batch).logits, before, rtol=0, atol=0)
                    self.assertEqual(restored.config.plb, model.config.plb)

    def test_leave_one_out_and_padding(self):
        catalog = Catalog(ROOT / 'data', 'Office')
        train = SequenceDataset(catalog, 'train')
        valid = SequenceDataset(catalog, 'valid')
        test = SequenceDataset(catalog, 'test')
        original = next(iter(catalog.interactions.values()))
        self.assertEqual(train.examples[0], (original[:1], original[1]))
        self.assertEqual(valid.examples[0], (original[:-2], original[-2]))
        self.assertEqual(test.examples[0], (original[:-1], original[-1]))
        for backbone in ('t5', 'llama'):
            batch = Collator(backbone, catalog)([train[0], train[1]])
            self.assertEqual(batch['labels'].shape, (2, 6))
            self.assertEqual(batch['input_ids'].shape[1], 11 if backbone == 't5' else 10)
            self.assertEqual(batch['attention_mask'][0, 0].item(), int(backbone == 't5'))

    def test_generation_returns_catalog_codes(self):
        catalog = SimpleNamespace(
            codes={0: (3, 5), 1: (3, 6), 2: (4, 7), 3: (4, 8)},
            groups={0: 0, 1: 0, 2: 1, 3: 1},
            group_ids=[0, 1], code_length=2, pad_id=0, eos_id=1,
        )
        for backbone in ('t5', 'llama'):
            with self.subTest(backbone=backbone):
                model = tiny_model(backbone).eval()
                inputs = torch.tensor([[3, 5], [4, 7]])
                codes, scores = recommend(model, catalog, backbone, inputs,
                                           torch.ones_like(inputs), num_beams=2)
                self.assertEqual(tuple(codes.shape), (2, 2, 2))
                self.assertTrue(torch.isfinite(scores).all())
                self.assertTrue((scores[:, :-1] >= scores[:, 1:]).all())
                self.assertTrue(all(tuple(row) in catalog.codes.values()
                                    for rows in codes.tolist() for row in rows))

    def test_colliding_codes_preserve_item_ranks(self):
        catalog = SimpleNamespace(code_to_items={(3, 5): [10, 11], (4, 6): [20]})
        result = sample_metrics([[3, 5], [4, 6]], 11, catalog, [1, 2])
        self.assertEqual(result['hit@1'], 0)
        self.assertEqual(result['hit@2'], 1)
        self.assertAlmostEqual(result['ndcg@2'], 1 / math.log2(3))


if __name__ == '__main__':
    unittest.main()
