r"""
extract_mswc.py - pull only the clips we need out of the 32 GB MSWC English audio archive

reads the archive ONCE, as a stream, and never unpacks the whole thing

keeps:
    1. every clip of our vocabulary words  (plus the colour/box parts for "<colour> box")
         -> <out>\vocab\<word>\<file>.opus
    2. a small sample of OTHER words for the _unknown_ class
         -> <out>\unknown_pool\<word>\<file>.opus
       (at most --unknown-per-word clips per word, at most --unknown-max in total)

also writes <out>\extracted_index.csv  (link, word, role) so the ingest step can join
the speaker ids from splits.tar.gz

use:
    python -m data_pipeline.steps.extract_mswc D:\...\en.tar.gz D:\...\dataset\raw\open\mswc_en
"""
import argparse
import csv
import tarfile
import time
from collections import Counter
from pathlib import Path

VOCAB_WORDS = {
    "move", "pick", "grab",                    # trigger synonyms
    "hand", "station", "base",                 # destinations
    "forward", "backward", "left", "right",    # jog
    "place", "drop",                           # release synonyms
    "yes", "no", "home", "stop",
}
OBJECT_PARTS = {"blue", "green", "red", "black", "box"}   # joined later into "<colour> box"
KEEP_ALL = VOCAB_WORDS | OBJECT_PARTS

# forms of our own words must NOT become "unknown", or the labels would contradict each other
NOT_UNKNOWN = KEEP_ALL | {
    "moves", "moved", "moving", "picks", "picked", "picking", "grabs", "grabbed", "grabbing",
    "hands", "handed", "stations", "bases", "based", "forwards", "backwards", "lefts", "rights",
    "places", "placed", "placing", "drops", "dropped", "dropping", "homes", "stops", "stopped",
    "stopping", "boxes", "boxed", "blues", "greens", "reds", "blacks",
}


def word_and_file(member_name):
    """archive paths end in .../<word>/<file>.opus - return (word, file)"""
    parts = member_name.replace("\\", "/").split("/")
    if len(parts) < 2 or not parts[-1].endswith(".opus"):
        return None, None
    return parts[-2].lower(), parts[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("archive", help="MSWC English audio, e.g. en.tar.gz")
    ap.add_argument("out", help="output folder, e.g. dataset\\raw\\open\\mswc_en")
    ap.add_argument("--unknown-per-word", type=int, default=3)
    ap.add_argument("--unknown-max", type=int, default=30000)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    unknown_count = Counter()
    unknown_total = 0
    kept = Counter()
    seen = 0
    t0 = time.time()

    with open(out / "extracted_index.csv", "w", newline="", encoding="utf-8") as idx_f:
        index = csv.writer(idx_f)
        index.writerow(["link", "word", "role"])

        # "r|*" = stream mode: one pass from start to end, no random seeking in the 32 GB file
        with tarfile.open(args.archive, "r|*") as tar:
            for m in tar:
                if not m.isfile():
                    continue
                seen += 1
                word, fname = word_and_file(m.name)
                if word is None:
                    continue

                if word in KEEP_ALL:
                    role, dest = "vocab", out / "vocab" / word / fname
                elif (word not in NOT_UNKNOWN
                      and unknown_count[word] < args.unknown_per_word
                      and unknown_total < args.unknown_max):
                    role, dest = "unknown", out / "unknown_pool" / word / fname
                    unknown_count[word] += 1
                    unknown_total += 1
                else:
                    continue

                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(tar.extractfile(m).read())
                index.writerow([f"{word}/{fname}", word, role])
                kept[role] += 1

                if seen % 200_000 == 0:
                    mins = (time.time() - t0) / 60
                    print(f"  {seen:>10,} clips scanned | kept vocab {kept['vocab']:,} "
                          f"unknown {kept['unknown']:,} | {mins:.1f} min")

    print()
    print(f"Done in {(time.time() - t0) / 60:.1f} min. Scanned {seen:,} clips.")
    print(f"Kept {kept['vocab']:,} vocabulary clips and {kept['unknown']:,} unknown-pool clips "
          f"from {len(unknown_count):,} different words.")
    print(f"Index: {out / 'extracted_index.csv'}")
    print("You can now delete the big archive.")


if __name__ == "__main__":
    main()
