# reports — EDA and quality check of the cleaned clips

Made by `python -m data_pipeline.steps.qc_eda`. These charts describe **all clips that
passed the quality check**, before the balancing into dataset_v1. Every chart has a CSV
with the same numbers next to it.

| folder | files | what it shows |
|---|---|---|
| `01_class_balance/` | `class_counts_by_source` | clips per class, coloured by source (the imbalance before balancing) |
| | `speakers_per_class` | distinct speakers (k-fold groups) per class |
| | `clips_per_speaker` | how many clips one speaker gives one class |
| `02_audio_properties/` | `speech_duration_hist` | length of the spoken word inside the 1 s clip, per source |
| | `loudness_hist` | RMS level of the clips, per source |
| `03_quality_check/` | `qc_class_summary.csv` | per class: clips, kept, rejected, speakers, sources |
| | `qc_reject_reasons.csv` | how many clips each rule removed |
| | `rejected_clips.csv` | every removed clip with its reason |
| `04_class_examples/` | `<class>.png` | one waveform + spectrogram per class (22) |
