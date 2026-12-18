"""RNN training with unique-trial splits; each training trial is presented once per epoch."""
from pathlib import Path
import argparse
import json
import math
import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, SubsetRandomSampler, Subset
from scipy import signal, special
from scipy.stats import gamma
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# EDIT THESE DEFAULTS, or override them with command-line options.
CONFIG = dict(
    input_pattern=2,       # 0: transient, 1: persistent, 2: mixed
    attention=False,
    suppression=False,
    epochs=900,
    seed=10,              # initialization and training-order seed
    split_seed=10,        # same seed gives matched held-out pairs across models
    batch_size=64,
    eval_interval=40,
    output_root="runs",    # results/ holds the trained models used for the manuscript
)

from .model import gaussian_bump, predicStim, RNNNet


def make_split(input_pattern, split_seed):
    """Hold out 10 of 100 position-direction pairs before any repetition.

    Mixed trials with the same pair stay together across input conditions.
    """
    pairs = np.random.default_rng(split_seed).permutation(100)
    val_pairs, train_pairs = pairs[:10], pairs[10:]
    if input_pattern == 2:
        train = np.concatenate((train_pairs, train_pairs + 100))
        val = np.concatenate((val_pairs, val_pairs + 100))
        presentations = train.copy()
    else:
        train, val = train_pairs.copy(), val_pairs.copy()
        presentations = train.copy()
    assert set(train).isdisjoint(val)
    assert len(presentations) == len(train)
    assert len(set(presentations)) == len(presentations)
    return train.tolist(), val.tolist(), presentations.tolist()


def evaluate(model, loader, device, start_ms=0):
    # Historical validation uses the full trial; training excludes the first 50 ms.
    model.eval()
    squared_error, count = 0.0, 0
    with torch.no_grad():
        for stim, target, att in loader:
            stim = stim.transpose(0, 1).to(device)
            target = target.transpose(0, 1).float().to(device)
            output, _ = model(stim, att.transpose(0, 1).numpy())
            error = (output[start_ms:] - target[start_ms:]).square()
            squared_error += error.sum().item()
            count += error.numel()
    return squared_error / count


def train_model(config):
    cfg = {**CONFIG, **config}
    if cfg['input_pattern'] not in (0, 1, 2):
        raise ValueError('input_pattern must be 0, 1, or 2')
    if min(cfg['epochs'], cfg['batch_size'], cfg['eval_interval']) < 1:
        raise ValueError('epochs, batch_size, and eval_interval must be positive')
    random.seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg['seed'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    pattern = cfg['input_pattern']
    flags = (pattern, bool(cfg['attention']), bool(cfg['suppression']))
    names = {
        (0, False, False): 'baseline_trans',
        (0, True, False): 'attention_trans',
        (1, False, False): 'baseline_pers',
        (1, False, True): 'suppression_pers',
        (2, False, False): 'baseline_mix',
        (2, True, True): 'full',
    }
    mode = ['trans', 'pers', 'mix'][pattern]
    name = names.get(flags, f"{mode}_attention{int(flags[1])}_suppression{int(flags[2])}")
    root = Path(cfg['output_root']).expanduser()
    run = checkpoints = root / f'cpkt_{name}'
    figures = root / f'img_{name}'
    # Never overwrite historical or previous runs. Use another --output-root.
    if any(p.exists() for p in (checkpoints, figures)):
        raise FileExistsError(f"Output already exists: {checkpoints} or {figures}; choose another --output-root.")
    checkpoints.mkdir(parents=True, exist_ok=False)
    figures.mkdir(parents=True, exist_ok=False)
    dataset = predicStim(50, 100, 100, 160,
                        input_pattern=cfg['input_pattern'], sigma=5,
                        stiDelay=50, gammaInput=False, cd_step=False,
                        sacDur=50, sacAmp=25.0)
    train_ids, val_ids, presentation_ids = make_split(cfg['input_pattern'], cfg['split_seed'])
    assert len(dataset) == (200 if cfg['input_pattern'] == 2 else 100)
    generator = torch.Generator().manual_seed(cfg['seed'])
    training = DataLoader(dataset, batch_size=cfg['batch_size'],
        sampler=SubsetRandomSampler(presentation_ids, generator=generator))
    train_eval = DataLoader(Subset(dataset, train_ids), batch_size=cfg['batch_size'])
    validation = DataLoader(Subset(dataset, val_ids), batch_size=cfg['batch_size'])
    cfg.update(device=str(device), unique_training_trials=len(train_ids),
               unique_validation_trials=len(val_ids), presentations_per_epoch=len(presentation_ids),
               training_metric_start_ms=50, validation_metric_start_ms=0,
               checkpoint_epoch_index='zero-based', history_epoch_index='zero-based')
    (run / 'config.json').write_text(json.dumps(cfg, indent=2))
    (run / 'split.json').write_text(json.dumps(dict(
        train_indices=train_ids, validation_indices=val_ids,
        training_presentation_indices=presentation_ids,
        index_layout='condition, direction, starting-position index; 50 positions per direction'), indent=2))
    model = RNNNet(100, 2, 100, useAtt=cfg['attention'], useSup=cfg['suppression'],
                   W_att=0.8, sigma_att=15).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-3)
    history, k_history = [], []
    print(f"Output: {run.resolve()}\nDevice: {device}; unique train/validation: "
          f"{len(train_ids)}/{len(val_ids)}; presentations/epoch: {len(presentation_ids)}", flush=True)
    for epoch in range(cfg['epochs']):
        model.train()
        for stim, target, att in training:
            stim = stim.transpose(0, 1).to(device)
            target = target.transpose(0, 1).float().to(device)
            optimizer.zero_grad()
            output, _ = model(stim, att.transpose(0, 1).numpy())
            loss = nn.functional.mse_loss(output[50:], target[50:])
            loss.backward()
            optimizer.step()
            k_history.append((epoch, model.k.item()))
        if epoch % cfg['eval_interval'] == 0 or epoch == cfg['epochs'] - 1:
            train_mse = evaluate(model, train_eval, device, start_ms=50)
            val_mse = evaluate(model, validation, device, start_ms=0)
            history.append((epoch, train_mse, val_mse, model.k.item()))
            # Plain state_dict for compatibility with existing model-loading code.
            torch.save(model.state_dict(), checkpoints / f'rnn-{pattern}{epoch}.pt')
            np.savetxt(run / 'mse_history.csv', history, delimiter=',',
                       header='epoch,train_mse,validation_mse,k', comments='')
            np.savetxt(run / 'k_history.csv', k_history, delimiter=',',
                       header='epoch,k', comments='')
            print(f"Epoch {epoch + 1}: train={train_mse:.6g}, "
                  f"validation={val_mse:.6g}, k={model.k.item():.5g}", flush=True)
    torch.save(model.state_dict(), checkpoints / 'final.pt')
    values = np.asarray(history)
    fig, ax = plt.subplots()
    ax.plot(values[:, 0], values[:, 1], label='Training (t ≥ 50 ms)')
    ax.plot(values[:, 0], values[:, 2], label='Validation (full trial)')
    ax.set(xlabel='Epoch', ylabel='MSE', yscale='log')
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / 'mse.png', dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots()
    kh = np.asarray(k_history)
    ax.plot(kh[:, 0], kh[:, 1])
    ax.set(xlabel='Epoch', ylabel='Suppression parameter k')
    fig.tight_layout()
    fig.savefig(figures / 'k.png', dpi=180)
    plt.close(fig)
    return run


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-pattern', type=int, choices=[0, 1, 2], default=CONFIG['input_pattern'])
    parser.add_argument('--attention', action=argparse.BooleanOptionalAction, default=CONFIG['attention'])
    parser.add_argument('--suppression', action=argparse.BooleanOptionalAction, default=CONFIG['suppression'])
    for key in ['epochs', 'seed', 'split_seed', 'batch_size', 'eval_interval']:
        parser.add_argument('--' + key.replace('_', '-'), type=int, default=CONFIG[key])
    parser.add_argument('--output-root', default=CONFIG['output_root'])
    return vars(parser.parse_args())


if __name__ == '__main__':
    train_model(parse_args())
