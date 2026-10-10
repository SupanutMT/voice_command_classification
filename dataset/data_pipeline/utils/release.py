"""
release.py - package a built dataset folder: zip it and fingerprint it
"""
import hashlib
import zipfile


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def zip_folder(folder, zip_path):
    """zip `folder` so it unpacks as <folder name>/... ; files in sorted order"""
    files = sorted(p for p in folder.rglob("*") if p.is_file())
    tmp = zip_path.with_suffix(".zip.part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in files:
            z.write(p, p.relative_to(folder.parent).as_posix())
    tmp.replace(zip_path)
    return len(files)
