"""
Logic behind pages/5_Interactive_Pipeline.py (kept free of Streamlit so it can be tested on its own).

Reuses the existing pipeline in utils/seeg_fingerprint.py (load_run, make_windows, evaluate, ...)
and adds: upload validation, splits scaled to the recording length, device-aware training with a
progress callback, and head-only / full fine-tuning of a pre-trained Net1D.
"""
import copy
import json
import time
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from utils.seeg_fingerprint_hw4 import (build_net1d, evaluate, good_channels, load_model,  # noqa: F401
                                    load_run, make_windows, set_seed)

# Time blocks (s) of run 1 in the original experiments: separated by 5 s gaps.
ORIGINAL_SPLITS = {'train': (0.0, 180.0), 'val': (185.0, 240.0), 'test': (245.0, 300.0)}
GAP = 5.0
DEFAULT_CONFIG = dict(fs=256, win_sec=1.0, norm='global', avg_ref=True)
MIN_WINDOWS = {'train': 10, 'val': 3, 'test': 3}      # per contact, at stride = window


# ----------------------------------------------------------------------------- environment
def get_device():
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def device_label():
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'


def default_settings(device):
    """Training defaults. A CPU gets fewer epochs and fewer (more strided) training windows."""
    if device == 'cuda':
        return dict(epochs=60, patience=10, stride_sec=0.1, batch_size=128)
    return dict(epochs=20, patience=5, stride_sec=0.5, batch_size=128)


def pipeline_config(pretrained_path):
    """fs / window / normalization / reference taken from the pre-trained model's saved results."""
    cfg, source = dict(DEFAULT_CONFIG), 'built-in defaults'
    rj = Path(pretrained_path).parent.parent / 'results.json'
    if rj.exists():
        try:
            res = json.loads(rj.read_text())
            entry = res.get('Net1D') or next(iter(res.values()), {})
            saved = entry.get('config', {})
            for k in cfg:
                if k in saved:
                    cfg[k] = saved[k]
            source = f'saved config of the pre-trained model ({rj.parent.name})'
        except (ValueError, AttributeError):
            pass
    return cfg, source


# ----------------------------------------------------------------------------- ingest / validation
def inspect_edf(path):
    """Header only: sampling rate, duration, channel names. Raises ValueError if unreadable."""
    try:
        raw = mne.io.read_raw_edf(path, preload=False, verbose=False)
    except Exception as e:                                           # mne raises several types
        raise ValueError(f'Could not read this file as EDF ({type(e).__name__}: {e})') from e
    return dict(sfreq=float(raw.info['sfreq']), duration=raw.n_times / raw.info['sfreq'],
                n_channels=len(raw.ch_names), ch_names=list(raw.ch_names))


def read_channel_table(path):
    """Channel metadata TSV. Needs the columns `name` and `status` (as in BIDS channels.tsv)."""
    try:
        df = pd.read_csv(path, sep='\t')
    except Exception as e:
        raise ValueError(f'Could not read this file as a tab-separated table ({e})') from e
    missing = {'name', 'status'} - set(df.columns)
    if missing:
        raise ValueError(f'Missing column(s) {sorted(missing)}. Expected a tab-separated file with '
                         f'columns "name" and "status"; found {list(df.columns)[:8]}.')
    df = df.dropna(subset=['name'])
    if df.empty:
        raise ValueError('The channel table has no rows.')
    return df


def channel_report(table, edf_name_lists):
    """Contacts marked good in the table AND present in every EDF (same rule as good_channels)."""
    status = table['status'].astype(str).str.strip().str.lower()
    good = list(dict.fromkeys(table.loc[status == 'good', 'name']))
    keep = [c for c in good if all(c in names for names in edf_name_lists)]
    n_unique = table['name'].nunique()
    return dict(channels=keep, n_table=n_unique, n_good=len(good), n_bad=n_unique - len(good),
                n_missing=len(good) - len(keep),
                missing_examples=[c for c in good if c not in keep][:5])


def scaled_splits(duration, win_sec):
    """
    Blocks (s) of run 1 for train / val / test.
    >= 300 s: exactly the original blocks (the rest of the recording is not used).
    <  300 s: same proportions (180 : 55 : 55) and 5 s gaps, scaled to the usable time.
    Raises ValueError when a block would hold too few windows.
    """
    if duration >= ORIGINAL_SPLITS['test'][1]:
        return dict(ORIGINAL_SPLITS)
    unit = (duration - 2 * GAP) / 290.0
    n_train, n_val = 180.0 * unit, 55.0 * unit
    splits = {'train': (0.0, n_train),
              'val': (n_train + GAP, n_train + GAP + n_val),
              'test': (n_train + 2 * GAP + n_val, duration)}
    for name, (a, b) in splits.items():
        if (b - a) < MIN_WINDOWS[name] * win_sec:
            need = 2 * GAP + (MIN_WINDOWS['train'] * win_sec) * 290.0 / 180.0
            raise ValueError(f'Run 1 is {duration:.0f} s long, too short for {win_sec:g} s windows: the {name} '
                             f'block would hold fewer than {MIN_WINDOWS[name]} windows per contact. '
                             f'At least about {np.ceil(need):.0f} s is needed.')
    return splits


# ----------------------------------------------------------------------------- data preparation
def prepare_data(run1_path, run2_path, channels, cfg):
    """
    Load, filter, resample and window the recordings exactly like build_loaders does.
    Normalization statistics come from the training block of run 1 only.
    Returns a dict holding the normalized run-1 signal (for building training windows later) and the
    validation / test / run-2 windows.
    """
    fs, win_sec, norm, avg_ref = cfg['fs'], cfg['win_sec'], cfg['norm'], cfg['avg_ref']
    win = int(round(win_sec * fs))
    sec = lambda s: int(round(s * fs))                                           # noqa: E731

    run1 = load_run(run1_path, channels, fs, avg_ref)
    run2 = load_run(run2_path, channels, fs, avg_ref) if run2_path else None
    splits = scaled_splits(run1.shape[1] / fs, win_sec)

    if norm in ('global', 'channel'):
        a, b = splits['train']
        block = run1[:, sec(a):sec(b)]
        if norm == 'global':
            mu, sd = block.mean(), block.std()
        else:
            mu, sd = block.mean(1, keepdims=True), block.std(1, keepdims=True) + 1e-8
        run1 = ((run1 - mu) / sd).astype(np.float32)
        run2 = ((run2 - mu) / sd).astype(np.float32) if run2 is not None else None
    elif norm != 'window':
        raise ValueError("norm must be 'global', 'channel' or 'window'")

    def windows(data, start, stop, stride):
        X, y = make_windows(data, start, stop, win, stride)
        return window_normalize(X, norm), y

    evals = {n: windows(run1, sec(splits[n][0]), sec(splits[n][1]), win) for n in ('val', 'test')}
    if run2 is not None:
        evals['run2'] = windows(run2, 0, run2.shape[1], win)
    return dict(channels=list(channels), cfg=dict(cfg), win=win, splits=splits, run1=run1,
                duration1=run1.shape[1] / fs, duration2=None if run2 is None else run2.shape[1] / fs,
                evals=evals, has_run2=run2 is not None)


def window_normalize(X, norm):
    if norm == 'window':
        return ((X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-8)).astype(np.float32)
    return X.astype(np.float32)


def train_windows(prep, stride_sec):
    cfg, fs = prep['cfg'], prep['cfg']['fs']
    a, b = prep['splits']['train']
    stride = max(1, int(round(stride_sec * fs)))
    X, y = make_windows(prep['run1'], int(round(a * fs)), int(round(b * fs)), prep['win'], stride)
    return window_normalize(X, cfg['norm']), y


def count_train_windows(prep, stride_sec):
    """Windows per contact times contacts, without building them."""
    fs = prep['cfg']['fs']
    a, b = prep['splits']['train']
    n_samples = int(round(b * fs)) - int(round(a * fs))
    stride = max(1, int(round(stride_sec * fs)))
    per = (n_samples - prep['win']) // stride + 1
    return per * len(prep['channels'])


def make_loader(X, y, batch_size, shuffle, device):
    ds = TensorDataset(torch.from_numpy(X).unsqueeze(1), torch.from_numpy(y))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, pin_memory=(device == 'cuda'))


# ----------------------------------------------------------------------------- fine-tuning helpers
def make_transfer_model(source_model, n_classes, freeze=True):
    """
    Copy of a trained Net1D with a fresh head for `n_classes`.
    freeze=True: only the head trains; the backbone stays in eval mode (BatchNorm uses stored
    statistics, Dropout off) even though train_model-style loops call model.train() every epoch.
    freeze=False: full fine-tuning (only the head is re-initialised).
    Pass a model freshly returned by load_model(), not one that is already a transfer model.
    """
    model = copy.deepcopy(source_model)
    model.dense = nn.Linear(model.dense.in_features, n_classes)
    model.n_classes = n_classes
    model.build_info = {'builder': 'build_net1d', 'kwargs': {'n_classes': n_classes}}
    if not freeze:
        return model

    for name, p in model.named_parameters():
        p.requires_grad = name.startswith('dense.')            # not "any Linear": SE blocks use Linear too
    original_train = model.train

    def train(mode=True):
        original_train(mode)
        if mode:
            for m in model.modules():
                if isinstance(m, (nn.Dropout, nn.BatchNorm1d)):
                    m.eval()
        return model

    model.train = train
    return model


def n_params(model):
    return (sum(p.numel() for p in model.parameters()),
            sum(p.numel() for p in model.parameters() if p.requires_grad))


def backbone_snapshot(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items() if not k.startswith('dense.')}


def backbone_unchanged(model, snapshot):
    now = model.state_dict()
    return all(torch.equal(now[k].cpu(), v.cpu()) for k, v in snapshot.items())

@torch.no_grad()
def topk_accuracy(model, loader, k=5):
    device = next(model.parameters()).device
    hit = n = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        top = model(x).topk(min(k, model(x).shape[1]), dim=1).indices
        hit += (top == y[:, None]).any(1).sum().item()
        n += len(y)
    return hit / n
# ----------------------------------------------------------------------------- training
def benchmark_step_seconds(device, win, batch_size, n_classes=10, n_steps=3):
    """Seconds per training step for Net1D on this machine (fresh model, random data)."""
    model = build_net1d(n_classes).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randn(batch_size, 1, win, device=device)
    y = torch.randint(0, n_classes, (batch_size,), device=device)

    def step():
        opt.zero_grad()
        F.cross_entropy(model(x), y).backward()
        opt.step()
        if device == 'cuda':
            torch.cuda.synchronize()

    step()                                                          # warm-up
    t = time.perf_counter()
    for _ in range(n_steps):
        step()
    return (time.perf_counter() - t) / n_steps


def fit(model, loaders, device, epochs, lr, patience, weight_decay=1e-2, on_epoch=None):
    """
    Same procedure as seeg_fingerprint.train_model (AdamW, early stopping and model selection on
    validation accuracy only) plus a per-epoch callback for live progress.
    Returns (model with the best weights, history, best_epoch).
    """
    model.to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr,
                            weight_decay=weight_decay)
    history, best_acc, best_epoch, best_state, bad = [], -1.0, 0, None, 0
    for epoch in range(epochs):
        model.train()
        total = n = 0
        for x, y in loaders['train']:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
            n += len(y)
        val_acc, val_loss = evaluate(model, loaders['val'])
        history.append({'epoch': epoch, 'train_loss': total / n, 'val_loss': val_loss, 'val_acc': val_acc})
        if val_acc > best_acc:
            best_acc, best_epoch, bad = val_acc, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if on_epoch:
            on_epoch(history, best_epoch)
        if bad >= patience:
            break
    model.load_state_dict(best_state)
    return model, history, best_epoch


PARADIGMS = {
    'scratch': 'Net1D, trained from scratch',
    'ft_head': 'Net1D, fine-tuned (head only)',
    'ft_full': 'Net1D, fine-tuned (all layers)',
}


def run_training(prep, paradigm, settings, pretrained_path, device, on_epoch=None):
    """Train one model on prepared data and evaluate it. Returns a result dict (model on the CPU)."""
    n_classes = len(prep['channels'])
    set_seed(settings['seed'])
    Xtr, ytr = train_windows(prep, settings['stride_sec'])
    bs = settings['batch_size']
    loaders = {'train': make_loader(Xtr, ytr, bs, True, device)}
    loaders.update({k: make_loader(X, y, bs, False, device) for k, (X, y) in prep['evals'].items()})

    if paradigm == 'scratch':
        model = build_net1d(n_classes)
    else:
        model = make_transfer_model(load_model(pretrained_path), n_classes, freeze=(paradigm == 'ft_head'))
    total, trainable = n_params(model)
    snapshot = backbone_snapshot(model) if paradigm == 'ft_head' else None

    t0 = time.perf_counter()
    model, history, best_epoch = fit(model, loaders, device, settings['epochs'], settings['lr'],
                                     settings['patience'], on_epoch=on_epoch)
    seconds = time.perf_counter() - t0
    if snapshot is not None and not backbone_unchanged(model, snapshot):
        raise RuntimeError('The backbone changed during head-only training (this should not happen).')

    metrics = {'train_acc': evaluate(model, loaders['train'])[0],
               'val_acc': evaluate(model, loaders['val'])[0],
               'test_acc': evaluate(model, loaders['test'])[0],
               'test_top5': topk_accuracy(model, loaders['test'])}
    if 'run2' in loaders:
        metrics['run2_acc'] = evaluate(model, loaders['run2'])[0]
        metrics['run2_top5'] = topk_accuracy(model, loaders['run2'])
    model.cpu()
    if device == 'cuda':
        torch.cuda.empty_cache()
    return dict(paradigm=paradigm, label=PARADIGMS[paradigm], model=model, history=history,
                best_epoch=best_epoch, metrics=metrics, n_params=total, trainable=trainable,
                n_classes=n_classes, n_train_windows=len(ytr), seconds=seconds, device=device,
                settings=dict(settings))


@torch.no_grad()
def predict(model, window):
    """Class probabilities for one window (1-D array), run on the CPU."""
    model.eval()
    x = torch.from_numpy(np.ascontiguousarray(window)).float().reshape(1, 1, -1)
    return torch.softmax(model(x), dim=1)[0].numpy()