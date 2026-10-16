# dataset/ — how dataset_v1 is made

This folder holds the **code** that turns the raw open datasets into `dataset_v1.zip`.
The data folders (`raw/`, `interim/`, `generated_dataset/`) exist only on Supanut's PC
(about 9.5 GB). In git they are empty placeholders.

```text
dataset/
├── data_pipeline/
│   ├── config.py            paths, the 22-class vocabulary, quality limits
│   ├── utils/               general tools, reused by every build_v*.py
│   │   ├── audio.py         read/write wav, loudness stats, energy-based word trimming
│   │   ├── noise.py         noise-floor estimate, white / pink / brown noise
│   │   ├── transform.py     fit to 1 s, re-centre the word, fill zero padding
│   │   ├── sampling.py      per-class ceiling, speaker round-robin, source mix
│   │   ├── splits.py        speaker-grouped train/test split + k-fold, leak check
│   │   ├── manifest.py      clip ids, train.csv / test.csv / details.csv
│   │   ├── release.py       zip + sha256
│   │   └── plots.py         chart style for the reports
│   ├── steps/               shared preparation: raw -> interim (run once, in this order)
│   │   ├── extract_mswc.py  pull our words out of the 32 GB MSWC archive
│   │   ├── ingest_open.py   convert everything to 16 kHz mono wav + manifest_open.csv
│   │   ├── make_joined.py   build "blue box" ... from same-speaker MSWC clips
│   │   ├── make_silence.py  more _silence_ variety and groups
│   │   └── qc_eda.py        quality check -> interim/qc/manifest_qc.csv + reports/
│   └── build_v1.py          select, balance, split, package -> generated_dataset/dataset_v1.zip
├── raw/                     source data, untouched (local only)
├── interim/                 cleaned clips + manifests, shared by every version (local only)
├── generated_dataset/       built releases (local only)
├── reports/                 EDA charts and tables of the cleaning step (in git)
└── summarize_data_preparation/   walkthrough notebooks: how dataset_v1 was made, step by step
```

**New here? Start with `summarize_data_preparation/00_data_preparation_walkthrough.ipynb`.**
It follows two real clips from the download to `dataset_v1`, with the code of every stage,
before/after plots and audio. See `summarize_data_preparation/README.md`.

Run every script from this `dataset/` folder as a module (environment: `torch_env`):

```bat
python -m data_pipeline.steps.make_joined
python -m data_pipeline.steps.make_silence
python -m data_pipeline.steps.qc_eda
python -m data_pipeline.build_v1 --preview 1500,2000,2500,3000
python -m data_pipeline.build_v1
```

Each script has a `--limit` quick-test flag, can be stopped and run again, and prints
a summary at the end. A future `build_v2.py` only needs its own settings. It reuses
`utils/` and the `interim/` data.

## How dataset_v1 was built

1. **Sources.** Google Speech Commands v2 (105,829 clips, 35 words) and the English
   part of MSWC (only our words, plus a sample of other words for `_unknown_`), all
   converted to 16 kHz mono 16-bit WAV.
2. **Object classes.** `blue box`, `green box`, `red box`, `black box` do not exist as
   recordings. For every speaker who said both a colour and "box", the two words were
   trimmed by energy and joined with a 50–150 ms gap over quiet matching noise, at most
   2 pairs per speaker. Pairs longer than 1 s were rejected, never sped up.
   1,514 clips. **Limitation:** synthetic joins, not natural two-word speech.
3. **More `_silence_`.** The 6 background-noise files were split into 10 s blocks (one
   group each), plus 600 gain-scaled cuts (−20..0 dB) and 300 low-level synthetic
   white / pink / brown noise clips: 73 groups instead of 6.
4. **Quality check** of every clip (`reports/03_quality_check/qc_reject_reasons.csv`): decode errors,
   invalid MSWC labels, too quiet (not for silence), clipped, too short, no or too
   little speech, and words **cut off at the clip edge**. 4,700 of 101,446 clips
   removed. The cut-off check was confirmed by listening.
5. **Balancing** (`build_v1.py`, ceiling C = 2,000): command words up to 2,000 clips,
   objects in full, `_unknown_` 3,000 clips over 2,561 different words (≤ 100 per
   word), `_silence_` 1,473. At most 3 clips per speaker per class, speakers taken
   round-robin, and the Speech Commands / MSWC mix kept as available.
6. **Per clip.** Exactly 1.0 s. The word is re-centred: 49 % of Speech Commands clips
   were more than 100 ms off-centre, while MSWC was already centred. MSWC's
   digital-silence padding is filled with quiet noise at the clip's own level, so the
   two sources do not differ in an easy-to-learn way.
7. **Split.** About 20 % of speakers form the test set. The rest is train with 5 folds
   (StratifiedGroupKFold by speaker, seed 0). No speaker is in two parts; the build
   checks this.

Result: 28,975 clips (train 23,193 / test 5,782), 13,884 speakers / noise groups.
The per-class table is on the `dataset-v1` release page and in `dataset_v1/README.md`
inside the zip.

## Findings worth reporting

- MSWC labels come from automatic forced alignment: 3.5 % of MSWC clips start in the
  middle of the word. Speech Commands more often ends too early.
- Clip loudness is similar across sources (−20 to −25 dBFS typical). Word length is
  not: MSWC words are short (median ≈ 0.45 s), and the joined objects take 0.8–1.0 s.
- Some words exist in one source only, so source and word are partly confounded.

## Credits and licence

Google Speech Commands v2 (P. Warden, 2018) and MLCommons MSWC (M. Mazumder et al.,
2021), both **CC BY 4.0**. `dataset_v1` is shared under CC BY 4.0 too.
