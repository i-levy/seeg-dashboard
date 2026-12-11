import tempfile
from math import ceil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from utils import interactive_pipeline as ip

ROOT = Path(__file__).resolve().parent.parent

# The pre-trained model that "fine-tune" starts from. Its folder's results.json also supplies the
# sampling rate, window length and normalization used for every model on this page.
PRETRAINED_PATH = ROOT / 'results_hw4' / '5_sec_results' / 'sub-HUP060' / 'models' / 'Net1D.pt'

PARADIGM_ORDER = ['scratch', 'ft_head', 'ft_full']
DEFAULT_LR = {'scratch': 1e-3, 'ft_head': 1e-3, 'ft_full': 1e-4}
LR_OPTIONS = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3]

#st.set_page_config(page_title='SEEG fingerprinting', layout='wide')
st.title('Interactive Pipeline: Train or Fine-tune on Your Own Recordings')

# ----------------------------------------------------------------------------- reference tables
def reference_table(columns, rows, caption):
    """rows: {subject: (test values, run 2 values)}. The best value in each row is shown in bold."""
    index = pd.MultiIndex.from_tuples([(subj, part) for subj in rows for part in ('Test', 'Run 2')],
                                      names=['Subject', 'Set'])
    data = [vals for pair in rows.values() for vals in pair]
    df = pd.DataFrame(data, index=index, columns=columns)
    bold = lambda r: ['font-weight: bold' if v == r.max() else '' for v in r]
    st.table(df.style.apply(bold, axis=1).format('{:.1f}'))
    st.caption(caption)
 
 
st.subheader('Reference results')
st.markdown('**Table 1. 1-second windows**')
reference_table(
    ['MLP', '1D-CNN', 'TSOnly', 'GridOnly', 'TwoBranch'],
    {'HUP060': ([32.9, 45.2, 18.3, 33.3, 39.7], [30.7, 48.4, 18.5, 34.1, 39.8]),
     'HUP117': ([21.3, 46.1, 12.2, 25.2, 25.5], [21.6, 48.3, 11.3, 25.0, 24.9]),
     'HUP133': ([17.6, 34.6, 11.8, 18.7, 24.6], [16.4, 31.8, 9.5, 16.9, 22.8]),
     'Mean':   ([24.0, 41.9, 14.1, 25.7, 29.9], [22.9, 42.8, 13.1, 25.3, 29.1])},
    'Accuracy (%) for each subject, model, and test set (Run 1 test, Run 2). Bold marks the best model for each '
    'subject and test set. Chance accuracy for each subject is between 1/77 and 1/36 (1.3-2.8%). The mean rows '
    'are unweighted means over subjects.')
 
st.markdown('**Table 2. 5-second windows**')
reference_table(
    ['MLP', 'CNN', 'Net1D'],
    {'HUP060': ([36.9, 68.7, 70.2], [29.4, 70.7, 69.2]),
     'HUP117': ([21.2, 55.7, 65.5], [17.2, 58.3, 65.4]),
     'HUP133': ([13.7, 58.1, 52.8], [12.7, 50.4, 49.2]),
     'Mean':   ([23.9, 60.8, 62.8], [19.8, 59.8, 61.3])},
    'Accuracy (%) for each subject, model, and test set (Run 1 test, Run 2). Bold marks the best model for each '
    'subject and test set. Chance accuracy for each subject is between 1.3% and 2.8%. The mean rows are '
    'unweighted means over subjects.')
st.divider()

device = ip.get_device()
cfg, cfg_source = ip.pipeline_config(PRETRAINED_PATH)
pretrained_ok = PRETRAINED_PATH.exists()
defaults = ip.default_settings(device)


def fmt_time(seconds):
    return f'{seconds:.0f} s' if seconds < 90 else f'{seconds / 60:.1f} min'


def tmpdir():
    if '_tmp' not in st.session_state:
        st.session_state['_tmp'] = tempfile.TemporaryDirectory(prefix='seeg_')
    return Path(st.session_state['_tmp'].name)


def save_upload(upload, slot):
    """Write an uploaded file to disk once (mne reads from a path, not from memory)."""
    saved = st.session_state.setdefault('_saved', {})
    sig = (upload.name, upload.size)
    if saved.get(slot, (None, None))[0] != sig:
        path = tmpdir() / f'{slot}{Path(upload.name).suffix.lower()}'
        path.write_bytes(upload.getbuffer())
        saved[slot] = (sig, str(path))
    return Path(saved[slot][1])


@st.cache_data(show_spinner=False)
def inspect_edf(path, mtime):
    return ip.inspect_edf(path)


# sidebar
with st.sidebar:
    st.subheader('This computer')
    st.write(f'Training device: **{ip.device_label()}**')
    if device == 'cpu':
        st.caption('No GPU found. Training works on a CPU but is much slower, so the defaults use fewer '
                   'epochs and fewer training windows.')
    if st.button('Reset page'):
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.rerun()

# 1. upload
st.header('1. Upload your recordings')
st.caption('Run 1 is split into training, validation and test blocks. An optional run 2 is used only for '
           'testing. The channel table must be tab-separated with the columns `name` and `status` '
           '(contacts marked `good` are used).')
col1, col2, col3 = st.columns(3)
up1 = col1.file_uploader('Run 1 (.edf), required', type=['edf'], key='up_run1')
up2 = col2.file_uploader('Run 2 (.edf), optional', type=['edf'], key='up_run2')
upt = col3.file_uploader('Channel table (.tsv), required', type=['tsv'], key='up_tsv')

if up1 is None or upt is None:
    st.info('Upload run 1 and the channel table to continue.' +
            (' Run 2 can only be used together with run 1.' if up2 is not None and up1 is None else ''))
    st.stop()

problems, warnings = [], []
infos, table, report = {}, None, None
for slot, up, label in (('run1', up1, 'Run 1'), ('run2', up2, 'Run 2')):
    if up is None:
        continue
    path = save_upload(up, slot)
    try:
        infos[slot] = inspect_edf(str(path), path.stat().st_mtime)
    except ValueError as e:
        problems.append(f'{label} ({up.name}): {e}')
tpath = save_upload(upt, 'channels')
try:
    table = ip.read_channel_table(str(tpath))
except ValueError as e:
    problems.append(f'Channel table ({upt.name}): {e}')

if not problems:
    report = ip.channel_report(table, [i['ch_names'] for i in infos.values()])
    if len(report['channels']) < 2:
        edf_names = infos['run1']['ch_names'][:5]
        problems.append(f'Fewer than 2 usable contacts: {report["n_good"]} marked good in the table, '
                        f'{len(report["channels"])} of them present in every EDF. Table names such as '
                        f'{report["missing_examples"] or "(none marked good)"} must match the EDF channel names, '
                        f'for example {edf_names}.')
    try:
        ip.scaled_splits(infos['run1']['duration'], cfg['win_sec'])
    except ValueError as e:
        problems.append(str(e))
    for slot, i in infos.items():
        if abs(i['sfreq'] - cfg['fs']) > 1e-6:
            warnings.append(f'{slot.replace("run", "Run ")} is sampled at {i["sfreq"]:g} Hz and will be '
                            f'resampled to {cfg["fs"]} Hz.')

if problems:
    for p in problems:
        st.error(p)
    st.stop()
for w in warnings:
    st.warning(w)

summary = pd.DataFrame(
    [{'File': {'run1': 'Run 1', 'run2': 'Run 2'}[s], 'Name': (up1 if s == 'run1' else up2).name,
      'Sampling rate (Hz)': f"{i['sfreq']:g}", 'Duration (s)': f"{i['duration']:.0f}",
      'Channels in file': i['n_channels']} for s, i in infos.items()]).set_index('File')
st.dataframe(summary, width='stretch')
m1, m2, m3 = st.columns(3)
m1.metric('Usable contacts', len(report['channels']))
m2.metric('Marked bad in the table', report['n_bad'])
m3.metric('Marked good but missing from an EDF', report['n_missing'])
if report['n_missing']:
    st.caption(f'Not found in the EDF channel names, for example: {report["missing_examples"]}')
with st.expander('Pipeline settings (fixed)'):
    st.write(f'Sampling rate **{cfg["fs"]} Hz**, window **{cfg["win_sec"]:g} s**, normalization '
             f'**{cfg["norm"]}**, average reference **{"on" if cfg["avg_ref"] else "off"}**. '
             f'Source: {cfg_source}. Signals are high-passed at 1 Hz and notch-filtered at mains harmonics.')
    st.write('Contacts: ' + ', '.join(report['channels']))

sig = (up1.name, up1.size, up2.name if up2 else None, up2.size if up2 else None, upt.name, upt.size)
if st.session_state.get('prep') is not None and st.session_state.get('prep_sig') != sig:
    st.session_state.pop('prep')
    st.session_state['models'] = {}
    st.warning('The uploaded files changed, so the earlier data and models were cleared.')

if st.button('Load and prepare data', type='secondary' if st.session_state.get('prep') else 'primary'):
    with st.spinner('Reading, filtering and resampling the recordings (this can take a minute)...'):
        try:
            st.session_state['prep'] = ip.prepare_data(
                str(save_upload(up1, 'run1')), str(save_upload(up2, 'run2')) if up2 else None,
                report['channels'], cfg)
            st.session_state['prep_sig'] = sig
            st.session_state['models'] = {}
        except Exception as e:
            st.error(f'Could not prepare the data: {e}')
            st.stop()

prep = st.session_state.get('prep')
if prep is None:
    st.info('Click **Load and prepare data** to continue.')
    st.stop()

n_ch = len(prep['channels'])
rows = []
for name, label in (('train', 'Training'), ('val', 'Validation'), ('test', 'Test')):
    a, b = prep['splits'][name]
    rows.append({'Block': label, 'Time in run 1 (s)': f'{a:.0f} to {b:.0f}',
                 'Windows per contact': 'set by stride, see below' if name == 'train'
                 else str(len(prep['evals'][name][1]) // n_ch)})
if prep['has_run2']:
    rows.append({'Block': 'Run 2 (test only)', 'Time in run 1 (s)': f'whole run ({prep["duration2"]:.0f} s)',
                 'Windows per contact': str(len(prep['evals']['run2'][1]) // n_ch)})
st.dataframe(pd.DataFrame(rows).set_index('Block'), width='stretch')
if prep['duration1'] < 300:
    st.caption(f'Run 1 is {prep["duration1"]:.0f} s, shorter than the 300 s used originally, so the blocks were '
               'scaled to keep the same proportions and 5 s gaps.')
else:
    st.caption('Only the first 300 s of run 1 are used, as in the original experiments.')

# 2. choose paradigm
st.header('2. Choose how to build the model')
choices = ['scratch'] + (['finetune'] if pretrained_ok else [])
choice = st.radio('Paradigm', choices, format_func={
    'scratch': 'Train a new Net1D from scratch on my data',
    'finetune': 'Fine-tune the pre-trained Net1D on my data'}.get)
if not pretrained_ok:
    st.warning(f'The pre-trained model was not found at `{PRETRAINED_PATH}`, so only training from scratch is '
               'available. Change `PRETRAINED_PATH` at the top of this page.')
paradigm = 'scratch'
if choice == 'finetune':
    paradigm = st.radio('Fine-tuning mode', ['ft_head', 'ft_full'], format_func={
        'ft_head': 'Head only: keep the pre-trained layers frozen and train a new final layer',
        'ft_full': 'Full: train all layers, starting from the pre-trained weights (lower learning rate)'}.get)
    st.caption('The final layer is always new, because your contacts are different classes from the ones the '
               f'pre-trained model learned. Pre-trained model: `{PRETRAINED_PATH.parent.parent.name}`.')

with st.expander('Training settings'):
    s1, s2, s3 = st.columns(3)
    epochs = int(s1.number_input('Max epochs', 1, 500, defaults['epochs']))
    patience = int(s2.number_input('Early-stopping patience (epochs)', 1, 100, defaults['patience']))
    lr = s3.select_slider('Learning rate', LR_OPTIONS, value=DEFAULT_LR[paradigm], key=f'lr_{paradigm}',
                          format_func=lambda v: f'{v:.0e}')
    stride = float(s1.number_input('Training window stride (s)', 0.05, float(cfg['win_sec']),
                                   min(defaults['stride_sec'], float(cfg['win_sec'])), step=0.05, format='%.2f'))
    batch_size = int(s2.selectbox('Batch size', [32, 64, 128, 256], index=[32, 64, 128, 256].index(defaults['batch_size'])))
    seed = int(s3.number_input('Random seed', 0, 9999, 0))
settings = dict(epochs=epochs, patience=patience, lr=lr, stride_sec=stride, batch_size=batch_size, seed=seed)

n_train = ip.count_train_windows(prep, stride)
bench = st.session_state.setdefault('bench', {})
bkey = (device, prep['win'], batch_size)
if bkey not in bench:
    with st.spinner('Timing one training step on this computer...'):
        bench[bkey] = ip.benchmark_step_seconds(device, prep['win'], batch_size)
epoch_s = ceil(n_train / batch_size) * bench[bkey] * 1.15
mem_mb = n_train * prep['win'] * 4 / 1e6
st.caption(f'{n_train:,} training windows (about {mem_mb:,.0f} MB). Estimated time: about {fmt_time(epoch_s)} '
           f'epoch, up to about {fmt_time(epoch_s * epochs)} for {epochs} epochs (early stopping may end it sooner).')
if device == 'cpu' and epoch_s > 120:
    st.warning('Each epoch is estimated at over two minutes on a CPU. Consider a larger window stride or fewer '
               'epochs under Training settings.')
if mem_mb > 4000:
    st.warning('The training windows need several GB of memory. Consider a larger window stride.')

st.session_state.setdefault('models', {})
if st.button('Train model', type='primary'):
    prog = st.progress(0.0, text='Starting...')
    chart = st.empty()

    def on_epoch(history, best_epoch):
        k, h = len(history), history[-1]
        prog.progress(min(k / epochs, 1.0),
                      text=f'Epoch {k}/{epochs}: train loss {h["train_loss"]:.3f}, validation loss '
                           f'{h["val_loss"]:.3f}, validation accuracy {h["val_acc"]:.1%} '
                           f'(best {max(x["val_acc"] for x in history):.1%} at epoch {best_epoch + 1})')
        chart.line_chart(pd.DataFrame(history).set_index('epoch')[['train_loss', 'val_loss']])

    try:
        result = ip.run_training(prep, paradigm, settings, str(PRETRAINED_PATH), device, on_epoch=on_epoch)
        st.session_state['models'][paradigm] = result
        prog.empty()
        chart.empty()
        st.success(f'Finished in {fmt_time(result["seconds"])} on {ip.device_label()}. '
                   f'Test accuracy {result["metrics"]["test_acc"]:.1%}.')
    except Exception as e:
        prog.empty()
        st.error(f'Training failed: {e}')

models = st.session_state['models']
order = [k for k in PARADIGM_ORDER if k in models]
if not order:
    st.stop()

# 3. results
st.header('3. Results')
st.subheader('Training and validation loss')
fig, axes = plt.subplots(1, len(order), figsize=(5.5 * len(order), 4), sharey=True, squeeze=False)
for ax, key in zip(axes[0], order):
    hist = pd.DataFrame(models[key]['history'])
    ax.plot(hist['epoch'] + 1, hist['train_loss'], label='Train')
    ax.plot(hist['epoch'] + 1, hist['val_loss'], label='Validation')
    ax.axvline(models[key]['best_epoch'] + 1, color='gray', linestyle='--', linewidth=1,
               label='Best val. accuracy')
    ax.set_title(models[key]['label'], fontsize=10)
    ax.set_xlabel('Epoch')
    ax.grid(alpha=0.3)
axes[0][0].set_ylabel('Cross-entropy loss')
axes[0][0].legend()
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)
st.caption('Train loss is the running average over each epoch in training mode (dropout active); validation '
           'loss is computed in eval mode. The model kept is the one at the dashed line.')

st.subheader('Accuracy')
acc_rows = []
for key in order:
    r, m = models[key], models[key]['metrics']
    row = {'Model': r['label'], 'Train': m['train_acc'], 'Validation': m['val_acc'],
           'Test': m['test_acc'], 'Test top-5': m['test_top5']}
    if prep['has_run2']:
        row['Run 2'] = m['run2_acc']
        row['Run 2 top-5'] = m['run2_top5']
    row.update({'Trainable parameters': r['trainable'], 'Parameters': r['n_params']})
    acc_rows.append(row)
fmt = {c: '{:.1%}' for c in ('Train', 'Validation', 'Test', 'Test top-5', 'Run 2', 'Run 2 top-5')}
fmt.update({'Trainable parameters': '{:,}', 'Parameters': '{:,}'})
st.dataframe(pd.DataFrame(acc_rows).set_index('Model').style.format(fmt, na_rep=''), width='stretch')
st.caption(f'Chance level: {1 / n_ch:.1%} ({n_ch} contacts). Top-5 chance level: {min(5, n_ch) / n_ch:.1%}. Test = held-out time block of run 1'
           + ('; Run 2 = a separate recording.' if prep['has_run2'] else '.'))
with st.expander('Settings used'):
    st.json({models[k]['label']: {**models[k]['settings'], 'device': models[k]['device'],
                                  'training_windows': models[k]['n_train_windows'],
                                  'seconds': round(models[k]['seconds'], 1), **prep['cfg']} for k in order})

# 4. try a prediction
st.header('4. Try a prediction')
c1, c2, c3 = st.columns([2, 2, 1])
contact = c1.selectbox('Electrode contact', prep['channels'])
sources = ['Run 1 test block'] + (['Run 2'] if prep['has_run2'] else [])
source = c2.radio('Window source', sources, horizontal=True)
redraw = c3.button('Draw another window')

split = 'run2' if source == 'Run 2' else 'test'
X, y = prep['evals'][split]
ci = prep['channels'].index(contact)
candidates = np.flatnonzero(y == ci)
if len(candidates) == 0:
    st.warning(f'{source} has no windows for {contact}.')
    st.stop()

# keep the same window across reruns; draw a new one when the choice changes or on click
key = (st.session_state['prep_sig'], split, ci)
if redraw or st.session_state.get('draw_key') != key:
    st.session_state['draw_key'] = key
    st.session_state['draw_idx'] = int(np.random.choice(candidates))
idx = st.session_state['draw_idx']
window = X[idx]

fig, ax = plt.subplots(figsize=(9, 2.5))
ax.plot(np.arange(len(window)) / prep['cfg']['fs'], window, linewidth=0.8)
ax.set_xlabel('Time (s)')
ax.set_ylabel('Normalized amplitude')
ax.set_title(f'{contact} ({source}), window {idx}')
ax.grid(alpha=0.3)
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

cols = st.columns(len(order))
for col, k in zip(cols, order):
    probs = ip.predict(models[k]['model'], window)
    ranked = np.argsort(probs)[::-1]
    pred = int(ranked[0])
    rank = int(np.where(ranked == ci)[0][0]) + 1
    with col:
        st.subheader(models[k]['label'])
        st.metric('Predicted contact', prep['channels'][pred])
        if pred == ci:
            st.success(f'Correct ({probs[pred]:.1%} confidence)')
        else:
            st.error(f'Wrong: true contact {contact} ranked {rank} of {n_ch}')
        top = pd.DataFrame({'Contact': [prep['channels'][i] for i in ranked[:5]],
                            'Probability': probs[ranked[:5]]})
        st.dataframe(top.style.format({'Probability': '{:.1%}'}), hide_index=True, width='stretch')