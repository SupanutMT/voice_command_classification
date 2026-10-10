r"""
config.py - one place for paths, vocabulary and dataset settings

every other script imports this file, so changing the vocabulary or a path here
changes it everywhere

folder layout this file expects (dataset is the project folder):
    dataset\
        data_pipeline\            <- this file
            utils\                general tools shared by every build
            steps\                shared preparation: raw -> interim
            build_v*.py           one script per dataset version
        raw\open\speech_commands_v0.02\
        raw\open\mswc_en\vocab\, unknown_pool\, extracted_index.csv
        raw\open\splits.tar.gz
        raw\real\...              (board recordings, later)
        interim\clips\            (made by ingest)
        interim\manifest_*.csv    (made by ingest / joined / qc)
        generated_dataset\dataset_v*\   (built release folders + zips)
        reports\                  (EDA charts + summary csv)

run every script from the dataset\ folder as a module, e.g.
    python -m data_pipeline.steps.ingest_open
"""
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------- paths
PROJECT = Path(__file__).resolve().parent.parent      # dataset\
RAW = PROJECT / "raw"
INTERIM = PROJECT / "interim"
GENERATED = PROJECT / "generated_dataset"     # build_vN.py writes GENERATED / "dataset_vN"
REPORTS = PROJECT / "reports"
ROOT = INTERIM                                # old name, kept so older scripts still run

RAW_OPEN = RAW / "open"
SC_DIR = RAW_OPEN / "speech_commands_v0.02"
MSWC_DIR = RAW_OPEN / "mswc_en"
MSWC_INDEX = MSWC_DIR / "extracted_index.csv"
MSWC_SPLITS = RAW_OPEN / "splits.tar.gz"
RAW_REAL = RAW / "real"

CLIPS = INTERIM / "clips"
NOISE_DIR = CLIPS / "noise"                   # full-length noise files for augmentation

SR = 16000                                    # every clip is stored at 16 kHz mono int16

# ---------------------------------------------------------------- vocabulary (locked 7 oct 2026)
# token -> meaning group used by the state machine (synonyms share a group)
TOKENS = {
    "move": "trigger", "pick": "trigger", "grab": "trigger",
    "blue box": "object", "green box": "object", "red box": "object", "black box": "object",
    "hand": "destination", "station": "destination", "base": "destination",
    "forward": "jog", "backward": "jog", "left": "jog", "right": "jog",
    "place": "release", "drop": "release",
    "yes": "confirm", "no": "reject",
    "home": "home",
    "stop": "stop",
}
UNKNOWN, SILENCE = "_unknown_", "_silence_"
CLASSES = list(TOKENS) + [UNKNOWN, SILENCE]   # 22 classes

# single words used to BUILD the two-word object tokens (not classes on their own)
OBJECT_PARTS = ["blue", "green", "red", "black", "box"]

# ---------------------------------------------------------------- ingest settings
SC_UNKNOWN_PER_WORD = 300      # speech commands non-vocab words kept for _unknown_ (per word)
SILENCE_WIN_S = 1.0            # silence clips cut from background-noise files
SILENCE_HOP_S = 0.5

# basic quality limits (refined later in the quality-check step)
MIN_RMS_DBFS = -55.0           # quieter than this = probably empty
MAX_CLIP_FRAC = 0.001          # more than 0.1 % of samples at full scale = clipped
MIN_DURATION_S = 0.5


# ---------------------------------------------------------------- helpers
def token_dir(token):
    """folder-safe name: 'blue box' -> 'blue_box'"""
    return token.replace(" ", "_")


def class_of(word, role):
    """map a manifest row to its training class (None = not used as a class)"""
    if role == "silence":
        return SILENCE
    if role == "unknown":
        return UNKNOWN
    if role == "vocab" and word in TOKENS:
        return word
    return None                                # e.g. object parts ("blue", "box")


def load_manifest():
    """combine every manifest_*.csv (open data, board recordings, joined clips, ...)"""
    parts = sorted(INTERIM.glob("manifest_*.csv"))
    if not parts:
        raise FileNotFoundError(f"no manifest_*.csv in {INTERIM} - run ingest_open.py first")
    df = pd.concat([pd.read_csv(p, dtype={"speaker": str, "session": str}) for p in parts],
                   ignore_index=True)
    df["cls"] = [class_of(w, r) for w, r in zip(df["word"], df["role"])]
    df["group"] = df["cls"].map(TOKENS)
    return df


QC_DIR = INTERIM / "qc"                       # qc_eda.py output (not matched by manifest_*.csv)
QC_MANIFEST = QC_DIR / "manifest_qc.csv"


def load_qc():
    """the QC'd table: every manifest row + qc measures, qc_reason and keep"""
    if not QC_MANIFEST.exists():
        raise FileNotFoundError(f"{QC_MANIFEST} not found - run qc_eda.py first")
    df = pd.read_csv(QC_MANIFEST, dtype={"speaker": str, "session": str},
                     keep_default_na=False, na_values=[""])
    df["qc_reason"] = df["qc_reason"].fillna("")
    return df
