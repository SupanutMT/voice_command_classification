"""
readable_pipeline - a readable copy of the code that built dataset_v1

This package is DOCUMENTATION. The code that really built dataset_v1 is
dataset/data_pipeline/ and it stays the source of truth (v1 is frozen).
Every function here gives exactly the same result as the original; this is
checked by ../verify_readable_pipeline.py.

    audio_basics.py          read / write wav, loudness per frame, noise floor, noise
    stage1_collect.py        which words were kept, convert to 16 kHz wav, silence cuts
    stage2_object_words.py   "blue" + short gap + "box" from the same speaker
    stage3_silence.py        extra _silence_ clips: gain-scaled cuts and synthetic noise
    stage4_quality_check.py  find the word, detect cut-off words, the reject rules
    stage5_select.py         balance the classes (ceiling, speaker cap, source mix)
    stage6_clean_clip.py     exactly 1.0 s, word in the middle, zero padding filled
    stage7_split.py          test speakers, 5 folds, file names, leak check
"""
