"""Train PLB with the published main experiment settings."""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import EarlyStoppingCallback, LlamaConfig, T5Config, Trainer, TrainingArguments
from transformers.trainer_utils import seed_worker

from .data import Catalog, Collator, SequenceDataset
from .io import ROOT, read_json, set_seed, write_json
from .model import MODELS


class PLBTrainer(Trainer):
    """Use the experiment's data order and worker seeding."""

    def get_train_dataloader(self):
        return DataLoader(
            self.train_dataset, batch_size=self.args.per_device_train_batch_size,
            sampler=self._get_train_sampler(), collate_fn=self.data_collator,
            num_workers=self.args.dataloader_num_workers, pin_memory=self.args.dataloader_pin_memory,
            worker_init_fn=seed_worker if self.args.dataloader_num_workers else None,
        )

    def get_eval_dataloader(self, eval_dataset=None):
        dataset = self.eval_dataset if eval_dataset is None else eval_dataset
        return DataLoader(
            dataset, batch_size=self.args.per_device_eval_batch_size,
            sampler=self._get_eval_sampler(dataset), collate_fn=self.data_collator,
            num_workers=self.args.dataloader_num_workers, pin_memory=self.args.dataloader_pin_memory,
            worker_init_fn=seed_worker if self.args.dataloader_num_workers else None,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=['Office', 'Beauty', 'Grocery', 'Yelp'])
    parser.add_argument('--backbone', required=True, choices=MODELS)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--epochs', type=float)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--gradient-accumulation-steps', type=int)
    parser.add_argument('--workers', type=int)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--resume', type=Path, help='An explicit checkpoint directory')
    parser.add_argument('--sample-size', type=int, default=-1, help='Limit train/validation examples for a quick run')
    parser.add_argument('--max-steps', type=int, default=-1, help='Limit optimizer steps for a quick run')
    args = parser.parse_args()
    settings = read_json(ROOT / 'configs/main.json')
    training = settings['training'].copy()
    for key in ['seed', 'epochs', 'batch_size', 'gradient_accumulation_steps']:
        value = getattr(args, key)
        if value is not None:
            training[key] = value
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable; use --device cpu for a small check')
    output = args.output_dir or ROOT / 'outputs' / args.dataset / args.backbone / f"seed{training['seed']}"
    if output.exists() and any(output.iterdir()) and args.resume is None:
        parser.error(f'Output directory is not empty: {output}. Use --output-dir or --resume.')
    set_seed(training['seed'])
    catalog = Catalog(args.data_dir, args.dataset)
    train = SequenceDataset(catalog, 'train', training['max_history'], args.sample_size)
    valid = SequenceDataset(catalog, 'valid', training['max_history'], args.sample_size)
    config_class = T5Config if args.backbone == 't5' else LlamaConfig
    config = config_class.from_json_file(ROOT / 'configs' / f'{args.backbone}.json')
    config.vocab_size = len(catalog.vocab)
    config.plb = {
        **settings['datasets'][args.dataset][args.backbone],
        'group_token_ids': catalog.group_token_ids, 'target_length': catalog.code_length + 1,
        'dataset': args.dataset, 'backbone': args.backbone, 'max_history': training['max_history'],
    }
    model = MODELS[args.backbone](config)
    workers = args.workers if args.workers is not None else (4 if args.dataset == 'Yelp' else 8)
    trainer = PLBTrainer(
        model=model, train_dataset=train, eval_dataset=valid,
        data_collator=Collator(args.backbone, catalog),
        args=TrainingArguments(
            output_dir=str(output), seed=training['seed'],
            num_train_epochs=training['epochs'], max_steps=args.max_steps,
            per_device_train_batch_size=training['batch_size'],
            per_device_eval_batch_size=training['batch_size'],
            gradient_accumulation_steps=training['gradient_accumulation_steps'],
            learning_rate=training['learning_rate'], weight_decay=training['weight_decay'],
            warmup_ratio=training['warmup_ratio'], lr_scheduler_type=training['lr_scheduler_type'],
            optim='adamw_torch', eval_strategy='epoch', save_strategy='epoch',
            logging_steps=10, save_total_limit=2, load_best_model_at_end=True,
            metric_for_best_model='eval_loss', greater_is_better=False,
            remove_unused_columns=False, label_names=['labels'],
            dataloader_num_workers=workers, dataloader_pin_memory=False,
            report_to='none', use_cpu=args.device == 'cpu',
        ),
        callbacks=[EarlyStoppingCallback(training['early_stopping_patience'])],
    )
    model.config.use_cache = False
    trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
    trainer.save_state()
    trainer.save_model()
    write_json(output / 'vocab.json', catalog.vocab)
    write_json(output / 'run.json', {
        'dataset': args.dataset, 'backbone': args.backbone, 'training': training,
        'method': config.plb, 'workers': workers, 'sample_size': args.sample_size,
        'max_steps': args.max_steps, 'device': args.device,
    })


if __name__ == '__main__':
    main()
