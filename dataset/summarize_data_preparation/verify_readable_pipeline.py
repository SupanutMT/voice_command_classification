r"""
verify_readable_pipeline.py - prove that readable_pipeline/ gives exactly what built dataset_v1

Every check recomputes something with the readable code and compares it with what
the real pipeline (data_pipeline/) left on disk: interim clips, manifests,
interim/qc/manifest_qc.csv and generated_dataset/dataset_v1/. Audio is compared
sample by sample after 16-bit rounding (bit-identical), tables value by value.
Nothing is written.

use (from the dataset\ folder, inside torch_env):
    python summarize_data_preparation\verify_readable_pipeline.py --limit 50   quick test
    python summarize_data_preparation\verify_readable_pipeline.py              full check (a few minutes)
"""
import argparse
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))                   # readable_pipeline
sys.path.insert(0, str(HERE.parent))            # data_pipeline

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from data_pipeline import config  # noqa: E402
from readable_pipeline import audio_basics as audio  # noqa: E402
from readable_pipeline import stage1_collect as collect  # noqa: E402
from readable_pipeline import stage2_object_words as objects  # noqa: E402
from readable_pipeline import stage3_silence as silence  # noqa: E402
from readable_pipeline import stage4_quality_check as qc  # noqa: E402
from readable_pipeline import stage5_select as select  # noqa: E402
from readable_pipeline import stage6_clean_clip as clean  # noqa: E402
from readable_pipeline import stage7_split as split  # noqa: E402

DECODE_SAMPLE = 200             # clips per source decoded again from the raw files
MEASURE_SAMPLE = 2000           # speech clips measured again (+ 500 rejected ones)
SEED = 0
DATASET_DIR = config.GENERATED / "dataset_v1"

results = []


def report(check, original, compared, identical, note=""):
    results.append({"check": check, "original code": original, "compared": compared,
                    "identical": identical, "result": "OK" if compared == identical else "DIFF",
                    "note": note})
    print(f"  {results[-1]['result']:4}  {check}: {identical:,} / {compared:,} identical {note}")


def same_audio(recomputed, path):
    on_disk = audio.read_wav(path)
    saved = audio.as_saved_on_disk(recomputed)
    return len(saved) == len(on_disk) and np.array_equal(saved, on_disk)


# ---------------------------------------------------------------- stage 1
def check_stage1(manifest_open, limit):
    print("\nStage 1: collect and convert")
    index = pd.read_csv(config.MSWC_INDEX, dtype=str, keep_default_na=False)
    unknown = index[index["role"] == "unknown"]
    per_word = unknown["word"].value_counts()
    rule_ok = ((per_word <= collect.MSWC_UNKNOWN_PER_WORD).all()
               and not unknown["word"].isin(collect.NEVER_UNKNOWN).any()
               and len(unknown) <= collect.MSWC_UNKNOWN_TOTAL
               and index.loc[index["role"] == "vocab", "word"].isin(collect.KEEP_EVERY_CLIP).all())
    report("MSWC extraction rules hold in extracted_index.csv", "extract_mswc.py",
           len(index), len(index) if rule_ok else 0,
           f"({len(index) - len(unknown):,} vocab, {len(unknown):,} unknown from {len(per_word):,} words)")

    sc_rows = manifest_open[(manifest_open["source"] == "speech_commands")
                            & (manifest_open["role"] != "silence")]
    planned = {collect.interim_path_speech_commands(w, f): (r, collect.speech_commands_speaker(f.name))
               for w, r, f in collect.speech_commands_files(config.SC_DIR)}
    on_record = dict(zip(sc_rows["clip_path"], zip(sc_rows["role"], sc_rows["speaker"])))
    same = sum(planned.get(p) == v for p, v in on_record.items())
    report("Speech Commands files, roles and speaker ids", "ingest_open.py",
           max(len(planned), len(on_record)), same if len(planned) == len(on_record) else 0)

    n = limit or DECODE_SAMPLE
    rows = pd.concat([g.sample(min(n, len(g)), random_state=SEED)
                      for _, g in manifest_open[manifest_open["role"] != "silence"].groupby("source")])
    identical = 0
    for r in rows.itertuples():
        if r.source == "speech_commands":
            raw_path = config.SC_DIR / r.orig_path
        else:
            sub = "unknown_pool" if r.role == "unknown" else "vocab"
            raw_path = config.MSWC_DIR / sub / r.orig_path
        identical += same_audio(collect.load_as_16k_mono(raw_path), config.INTERIM / r.clip_path)
    report("raw file -> 16 kHz wav (decode + resample)", "ingest_open.py", len(rows), identical,
           "(random sample, both sources)")

    sil_rows = manifest_open[manifest_open["role"] == "silence"].set_index("clip_path")
    compared = identical = 0
    for noise_file in sorted((config.SC_DIR / "_background_noise_").glob("*.wav")):
        for name, start_s, samples in collect.silence_cuts(noise_file):
            clip_path = f"clips/open/speech_commands/{config.SILENCE}/{name}"
            compared += 1
            ok = (clip_path in sil_rows.index
                  and sil_rows.at[clip_path, "orig_path"]
                  == f"_background_noise_/{noise_file.name}@{start_s:.1f}s"
                  and same_audio(samples, config.INTERIM / clip_path))
            identical += ok
    compared = max(compared, len(sil_rows))
    report("background noise -> 1 s _silence_ cuts", "ingest_open.py", compared, identical)


# ---------------------------------------------------------------- stage 2
def check_stage2(manifest, limit):
    print("\nStage 2: object words")
    parts = objects.object_part_clips(manifest)
    boxes = parts[parts["word"] == "box"]
    joined = pd.read_csv(config.INTERIM / "manifest_joined.csv", dtype={"speaker": str})
    recorded = set(joined["clip_path"])
    made_paths, identical = set(), 0
    for colour in objects.COLOURS:
        colour_rows = parts[parts["word"] == colour]
        speakers = sorted(set(colour_rows["speaker"]) & set(boxes["speaker"]))
        if limit:
            speakers = speakers[:limit]
        for speaker in speakers:
            made, _ = objects.clips_for_speaker(colour, speaker,
                                                colour_rows[colour_rows["speaker"] == speaker],
                                                boxes[boxes["speaker"] == speaker])
            for k, clip, _info in made:
                path = f"clips/open/joined/{colour}_box/{speaker}_{k}.wav"
                made_paths.add(path)
                identical += path in recorded and same_audio(clip, config.INTERIM / path)
    compared = len(made_paths) if limit else max(len(made_paths), len(recorded))
    report("joined clips (pairs, trim, gain, gap, noise bed)", "make_joined.py", compared, identical)


# ---------------------------------------------------------------- stage 3
def check_stage3(limit):
    print("\nStage 3: extra silence")
    record = pd.read_csv(config.INTERIM / "manifest_silence.csv").set_index("clip_path")
    made = []
    for noise_file in sorted(silence.BACKGROUND_DIR.glob("*.wav")):
        for cut in silence.gain_scaled_cuts(noise_file, limit or silence.CUTS_PER_FILE):
            made.append((f"clips/open/silence_extra/gain/{cut['name']}", cut))
    for colour in silence.NOISE_COLOURS:
        for block in range(silence.SYNTHETIC_BLOCKS):
            for clip in silence.synthetic_noise_clips(colour, block)[:limit or None]:
                made.append((f"clips/open/silence_extra/synthetic/{clip['name']}", clip))
    identical = sum(path in record.index and record.at[path, "speaker"] == clip["group"]
                    and same_audio(clip["samples"], config.INTERIM / path) for path, clip in made)
    compared = len(made) if limit else max(len(made), len(record))
    report("gain-scaled cuts + synthetic noise (audio and group)", "make_silence.py",
           compared, identical)


# ---------------------------------------------------------------- stage 4
def check_stage4(qc_table, limit):
    print("\nStage 4: quality check")
    speech = qc_table[qc_table["role"].isin(qc.SPEECH_ROLES)]
    n = limit or MEASURE_SAMPLE
    sample = pd.concat([speech.sample(min(n, len(speech)), random_state=SEED),
                        speech[~speech["keep"]].sample(min(n // 4, (~speech["keep"]).sum()),
                                                       random_state=SEED)]).drop_duplicates("clip_path")
    columns = ["speech_start_s", "speech_end_s", "zero_frac", "cut_start", "cut_end"]
    identical = 0
    for r in sample.to_dict("records"):
        m = qc.measure_speech(audio.read_wav(config.INTERIM / r["clip_path"]))
        expected = [None if pd.isna(r[c]) else r[c] for c in columns]
        got = [m[c] for c in columns]
        identical += all((e is None and g is None) or (e is not None and g is not None
                         and (bool(e) == bool(g) if isinstance(g, bool) else np.isclose(e, g, atol=1e-9)))
                         for e, g in zip(expected, got))
    report("speech measures (start, end, zero share, cut flags)", "qc_eda.py + utils/audio.py",
           len(sample), identical, "(random sample + rejected clips)")

    clips = config.load_manifest()
    measures = qc_table.set_index("clip_path")[columns]
    clips = clips.join(measures, on="clip_path")
    crosses = pd.Series(False, index=clips.index)
    original_silence = (clips["role"] == "silence") & (clips["source"] == "speech_commands")
    for i in clips.index[original_silence]:
        group, crosses[i] = qc.silence_group(clips.at[i, "orig_path"])
        clips.at[i, "speaker"] = group
    clips["qc_reason"] = qc.reject_reasons(clips, crosses)
    expected = qc_table.set_index("clip_path").loc[clips["clip_path"]]
    identical = int(((clips["qc_reason"].to_numpy() == expected["qc_reason"].to_numpy())
                     & (clips["speaker"].to_numpy() == expected["speaker"].to_numpy())).sum())
    report("reject rules -> qc_reason, keep, silence groups", "qc_eda.py", len(clips), identical,
           f"({int((clips['qc_reason'] == '').sum()):,} kept)")


# ---------------------------------------------------------------- stages 5, 7, 6
def check_build(qc_table, limit):
    print("\nStage 5: select and balance")
    details = pd.read_csv(DATASET_DIR / "details.csv")
    chosen = select.select_dataset(qc_table)
    chosen = split.add_clip_ids(chosen)
    same = len(set(chosen["clip_id"]) & set(details["clip_id"]))
    report("selected clips (ceiling, speaker cap, source mix)", "build_v1.py + utils/sampling.py",
           max(len(chosen), len(details)), same)

    print("\nStage 7: split and package")
    chosen = split.split_train_test_and_folds(chosen, select.SEED)
    leaks = split.check_no_speaker_leak(chosen)
    chosen = split.number_files(chosen, select.rng_for(select.SEED, select.VERSION, "file names"))
    mine = chosen.set_index("clip_id")[["file", "split", "fold"]]
    theirs = details.set_index("clip_id")[["file", "split", "fold"]].reindex(mine.index)
    same_rows = ((mine["file"] == theirs["file"]) & (mine["split"] == theirs["split"])
                 & ((mine["fold"] == theirs["fold"]) | (mine["fold"].isna() & theirs["fold"].isna())))
    report("file name, split and fold of every clip", "build_v1.py + utils/splits.py",
           len(mine), int(same_rows.sum()), f"(speaker leaks: {leaks[0]} train/test, {leaks[1]} folds)")
    train, test, _ = split.release_tables(chosen)
    for name, table in [("train.csv", train), ("test.csv", test)]:
        on_disk = (DATASET_DIR / name).read_text(encoding="utf-8").replace("\r\n", "\n")
        recomputed = table.to_csv(index=False, lineterminator="\n")
        report(f"{name} byte for byte", "utils/manifest.py", 1, int(on_disk == recomputed))

    print("\nStage 6: clean each clip")
    rows = chosen if not limit else chosen.groupby("label").head(limit)
    identical, shifted, filled = 0, 0, 0
    started = time.time()
    for r in rows.to_dict("records"):
        samples = audio.read_wav(config.INTERIM / r["clip_path"])
        clip, info = clean.clean_clip(samples, r["speech_start_s"], r["speech_end_s"],
                                      select.rng_for(select.SEED, select.VERSION, r["clip_id"]))
        identical += same_audio(clip, DATASET_DIR / r["split"] / r["file"])
        shifted += info["shift_s"] != 0
        filled += info["filled_s"] > 0
    report("dataset_v1 wav files (1.0 s, re-centred, padding filled)",
           "build_v1.py + utils/transform.py", len(rows), identical,
           f"({shifted:,} re-centred, {filled:,} filled, {time.time() - started:.0f} s)")


# ---------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="quick test: small samples per check")
    args = parser.parse_args()
    started = time.time()

    manifest_open = pd.read_csv(config.INTERIM / "manifest_open.csv",
                                dtype={"speaker": str, "session": str})
    qc_table = config.load_qc()
    check_stage1(manifest_open, args.limit)
    check_stage2(config.load_manifest(), args.limit)
    check_stage3(args.limit)
    check_stage4(qc_table, args.limit)
    check_build(qc_table, args.limit)

    table = pd.DataFrame(results)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 60)
    print("\nSummary")
    print(table[["result", "check", "compared", "identical", "original code"]].to_string(index=False))
    n_diff = int((table["result"] != "OK").sum())
    print(f"\n{len(table) - n_diff} of {len(table)} checks identical"
          f"{' (--limit: samples only)' if args.limit else ''}, {time.time() - started:.0f} s")
    if n_diff:
        raise SystemExit(f"{n_diff} checks differ")


if __name__ == "__main__":
    main()
