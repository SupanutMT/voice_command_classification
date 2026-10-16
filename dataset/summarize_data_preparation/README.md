# summarize_data_preparation/ — how dataset_v1 was made, step by step

This folder explains the data preparation for people who were not there when it was built.
Nothing here changes any data. The notebooks are saved **with their outputs**, so you can
read them on GitHub or in VS Code without running anything.

```text
summarize_data_preparation/
├── README.md                              this file
├── 00_data_preparation_walkthrough.ipynb  START HERE: from the download to dataset_v1.zip
├── 01_quality_check_in_detail.ipynb       every quality-check rule, with a real rejected clip
├── verify_readable_pipeline.py            proof that readable_pipeline/ rebuilds dataset_v1 exactly
└── readable_pipeline/                     the pipeline code, rewritten to be easy to read
    ├── audio_basics.py          read/write wav, loudness per frame, noise floor, coloured noise
    ├── stage1_collect.py        which words were kept, convert to 16 kHz wav, silence cuts
    ├── stage2_object_words.py   "blue" + short gap + "box" from the same speaker
    ├── stage3_silence.py        extra _silence_: gain-scaled cuts, synthetic noise
    ├── stage4_quality_check.py  find the word, detect cut-off words, the 12 reject rules
    ├── stage5_select.py         balance the classes: ceiling 2,000, 3 per speaker, source mix
    ├── stage6_clean_clip.py     exactly 1.0 s, word in the middle, zero padding filled
    ├── stage7_split.py          test speakers, 5 folds, file names, leak check
    └── show.py                  plot and audio helpers for the notebooks (not pipeline code)
```

## What each notebook shows

**`00_data_preparation_walkthrough.ipynb`** follows two real clips (one MSWC, one Speech
Commands) through every stage, until they become `train15906.wav` and `train11687.wav`.

| section | content |
|---|---|
| 0 | the map: stages, scripts, files, and how many clips are left after each stage |
| 1 | what we downloaded: format, words, speakers, gaps in the data, and which decision each finding led to |
| 2–8 | one section per stage: why, the code, before/after waveforms and spectrograms, audio |
| 6.1 | why the ceiling is 2,000: the comparison of 1,500 / 2,000 / 2,500 / 3,000 |
| 9 | dataset_v1 at a glance, summary and limitations |

**`01_quality_check_in_detail.ipynb`** goes through the 12 reject rules: the exact code line,
how many clips each rule rejected, and a real rejected clip to see and hear. It also shows why
the cut-off rule uses 3 dB.

## Readable code vs. the real pipeline

The code that really built dataset_v1 is `dataset/data_pipeline/`. It is frozen like the
release and stays the source of truth. `readable_pipeline/` is a readable copy of it: one file
per stage, clear names, comments that explain *why*. The notebooks import this copy.

To be sure the copy is faithful, `verify_readable_pipeline.py` recomputes every stage with it and
compares the result with what the real pipeline left on disk: every interim clip, every QC
decision, the selection, the split and **all 28,975 wav files of dataset_v1, bit for bit**.
All 13 checks are identical.

Run it from the `dataset\` folder: `--limit 20` is a quick test (about 20 s), without it the full
check takes about 6 minutes.

```bat
cd /d D:\data_analytics\DA_Project\voice_command_classification\dataset
python summarize_data_preparation\verify_readable_pipeline.py --limit 20
python summarize_data_preparation\verify_readable_pipeline.py
```

## Running the notebooks yourself

They need the local data folders (`raw/`, `interim/`, `generated_dataset/`), which only exist on
Supanut's PC. Open them in VS Code or Jupyter with the `torch_env` environment, with the
notebook's own folder as the working directory. A full run takes about a minute each.

Listening tip: the Windows *Media Player* app cuts the start and end of 1-second clips. Use
the players in the notebooks, VS Code, VLC or Audacity.
