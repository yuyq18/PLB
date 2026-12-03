# PLB

This repository provides the official implementation for our KDD'27 paper, **Prefix-decoupled Loss Balancing for Item Fairness in Generative Recommendation**.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24775628.svg)](https://doi.org/10.5281/zenodo.24775628)

## Setup

Use Python 3.12 and a CUDA GPU. Experiments use PyTorch 2.7.1 and Transformers 4.51.0.

```bash
conda create -n PLB python=3.12 -y
conda activate PLB
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

## Data

Processed data and fixed semantic item codes for **Office, Beauty, and Grocery** are included. Each `data/<dataset>/` directory contains:

- `interactions.json`: chronological user interaction sequences.
- `index.json`: item-to-semantic-code mapping, including the group token.
- `groups.json`: item groups, with 0 for long-tail items and 1 for popular items.
- `vocab.json`: token vocabulary.

The last two interactions are held out for validation and testing, respectively. Histories are truncated to the most recent 20 items.

**Yelp data are not included because permission to redistribute our processed copy has not been confirmed.** Obtain data independently from the [official source](https://business.yelp.com/data/resources/open-dataset/) under the applicable [Yelp Dataset Terms](https://s3-media0.fl.yelpcdn.com/assets/srv0/engineering_pages/f64cb2d3efcc/assets/vendor/Dataset_User_Agreement.pdf), and prepare the same four files under `data/Yelp/`. Yelp configurations and reference metrics are retained; different processed inputs or semantic codes can change the results.

## Reproduction

Run commands from the repository root. Train and evaluate all six main configurations:

```bash
bash scripts/run_main.sh
```

The script uses GPU 0 by default. Select another GPU with `CUDA_VISIBLE_DEVICES=1 bash scripts/run_main.sh`. Each dataset/backbone pair runs once with its fixed best parameters; no hyperparameter search is performed.

To run one configuration:

```bash
export CUDA_VISIBLE_DEVICES=0 PYTHONHASHSEED=42
python -m plb.train --dataset Office --backbone t5
python -m plb.evaluate --checkpoint outputs/Office/t5/seed42
```

Use `--backbone llama` for Llama, or `--dataset Yelp` after preparing Yelp data, and adjust the checkpoint path accordingly. Models are trained from scratch. The checkpoint with the lowest validation loss is exported, and evaluation writes `test_metrics.json`.

Training and evaluation settings are in [configs/main.json](configs/main.json); backbone sizes are in [configs/t5.json](configs/t5.json) and [configs/llama.json](configs/llama.json). Preserve the default batch size, gradient accumulation, and validation schedule when reproducing results. Validation updates the prefix weights, while the EMA and routing bias are used only during training.

All six main configurations have been verified against the paper's results. Reference NDCG, Recall, Min, and CV at 20 are in [configs/reference_results.json](configs/reference_results.json). Decoding uses 20 constrained beams per group, merges 40 candidates, and returns the top 20.

Run the tests with:

```bash
python -m unittest discover -s tests -v
```

## Citation

Please cite our KDD'27 paper and the [PLB v1.0.0 software release](https://doi.org/10.5281/zenodo.24775628) when using PLB. See [CITATION.cff](CITATION.cff) for the authors and citation metadata.

## License

The code is licensed under [Apache 2.0](LICENSE). Third-party datasets remain subject to their respective terms.
