"""
Download every dataset the COME6111 labs need, into the folders the code expects.

    python get_data.py            # fetch everything that is missing
    python get_data.py lab6 lab7  # fetch only some labs

Lab 2 / Lab 3 : FVC2002 DB1_B fingerprints (80 .tif)  -> lab2/data, lab3/data   (already included in the zip)
Lab 4 / Lab 5 : Olivetti and LFW faces                  -> downloaded automatically by scikit-learn on first run
Lab 6         : CASIA-Iris-Interval (CASIA-IrisV4)      -> lab6/data/<subject>/L|R/*.jpg
Lab 7         : LibriSpeech dev-clean (OpenSLR 12)      -> lab7/data/LibriSpeech/dev-clean
"""
import os, sys, shutil, tarfile, zipfile, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
FVC_URL = "https://huggingface.co/datasets/tourmii/FVC2002/resolve/main/Dbs/Db1_b/{f}_{i}.tif"
CASIA_URL = "https://huggingface.co/datasets/chitradrishti/CASIA-IRIS/resolve/main/CASIA-Iris-Interval.zip"
LIBRI_URL = "https://www.openslr.org/resources/12/dev-clean.tar.gz"


def download(url, dst):
    print(f"  downloading {url}")
    tmp = dst + ".part"
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0)); done = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk: break
            f.write(chunk); done += len(chunk)
            if total: print(f"\r  {done / 1e6:7.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print(); os.replace(tmp, dst)


def get_fvc():
    for lab in ("lab2", "lab3"):
        d = os.path.join(HERE, lab, "data"); os.makedirs(d, exist_ok=True)
        missing = [(f, i) for f in range(101, 111) for i in range(1, 9) if not os.path.exists(os.path.join(d, f"{f}_{i}.tif"))]
        print(f"[{lab}] FVC2002 DB1_B: {80 - len(missing)}/80 images present")
        for f, i in missing:
            download(FVC_URL.format(f=f, i=i), os.path.join(d, f"{f}_{i}.tif"))


def get_faces():
    print("[lab4/lab5] Olivetti + LFW via scikit-learn (cached in ~/scikit_learn_data)")
    from sklearn.datasets import fetch_olivetti_faces, fetch_lfw_people, fetch_lfw_pairs
    fetch_olivetti_faces(); fetch_lfw_people(min_faces_per_person=20, color=True, resize=1.0)
    fetch_lfw_pairs(subset="test", color=True, resize=1.0)


def get_casia():
    d = os.path.join(HERE, "lab6", "data")
    if os.path.isdir(d) and len(os.listdir(d)) > 10:
        print("[lab6] CASIA-Iris-Interval already present"); return
    os.makedirs(d, exist_ok=True)
    z = os.path.join(HERE, "lab6", "CASIA-Iris-Interval.zip")
    if not os.path.exists(z):
        download(CASIA_URL, z)
    print("[lab6] extracting CASIA-Iris-Interval")
    with zipfile.ZipFile(z) as zf:
        zf.extractall(d)
    # flatten an extra top-level folder if the archive has one
    entries = [e for e in os.listdir(d) if not e.startswith(".")]
    if len(entries) == 1 and os.path.isdir(os.path.join(d, entries[0])) and not entries[0].isdigit():
        inner = os.path.join(d, entries[0])
        for e in os.listdir(inner): shutil.move(os.path.join(inner, e), d)
        os.rmdir(inner)
    os.remove(z)
    print(f"[lab6] {len(os.listdir(d))} subject folders in {d}")


def get_libri():
    d = os.path.join(HERE, "lab7", "data")
    if os.path.isdir(os.path.join(d, "LibriSpeech", "dev-clean")):
        print("[lab7] LibriSpeech dev-clean already present"); return
    os.makedirs(d, exist_ok=True)
    t = os.path.join(d, "dev-clean.tar.gz")
    if not os.path.exists(t):
        download(LIBRI_URL, t)                       # about 337 MB
    print("[lab7] extracting LibriSpeech dev-clean")
    with tarfile.open(t) as tf:
        tf.extractall(d)
    os.remove(t)


TASKS = {"lab2": get_fvc, "lab3": get_fvc, "lab4": get_faces, "lab5": get_faces, "lab6": get_casia, "lab7": get_libri}

if __name__ == "__main__":
    wanted = sys.argv[1:] or ["lab2", "lab4", "lab6", "lab7"]
    done = set()
    for w in wanted:
        fn = TASKS[w]
        if fn not in done:
            fn(); done.add(fn)
    print("All requested datasets are ready.")
