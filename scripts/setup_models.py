"""
One-time setup: download the 5 model repos + all pretrained weights into
external/  (replaces every `git clone`, `bash download.sh`, `wget`, `gdown`
cell of the Colab notebook). Safe to re-run: anything already present is skipped.

    python scripts/setup_models.py              # everything
    python scripts/setup_models.py --only simswap attgan
    python scripts/setup_models.py --check      # just report what is missing

No git / bash / wget needed (works on plain Windows).
"""
from __future__ import annotations

import argparse
import io
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import requests  # noqa: E402  (installed with gdown)
from tqdm import tqdm  # noqa: E402

from deepfake_defense import config  # noqa: E402

COMPONENTS = ["bisenet", "stargan", "simswap", "attgan", "starganv2", "inswapper"]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def download(url: str, dest: Path, min_bytes: int = 10_000) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size >= min_bytes:
        print(f"  [skip] {dest.name} already present")
        return True
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  downloading {url}")
    try:
        with requests.get(url, stream=True, timeout=60, allow_redirects=True,
                          headers={"User-Agent": "Mozilla/5.0"}) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0)) or None
            with open(tmp, "wb") as f, tqdm(total=total, unit="B", unit_scale=True,
                                             desc=dest.name, leave=False) as bar:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
                    bar.update(len(chunk))
    except Exception as e:
        print(f"  !! failed: {type(e).__name__}: {e}")
        tmp.unlink(missing_ok=True)
        return False
    if tmp.stat().st_size < min_bytes:
        head = tmp.read_bytes()[:200]
        print(f"  !! file too small ({tmp.stat().st_size} B) -- probably an HTML error page: {head!r}")
        tmp.unlink(missing_ok=True)
        return False
    tmp.replace(dest)
    print(f"  saved -> {dest}  ({dest.stat().st_size / 1e6:.1f} MB)")
    return True


def dropbox(url: str) -> str:
    return url.replace("?dl=0", "?dl=1")


def fetch_repo(name: str) -> Path:
    owner_repo, sha = config.REPOS[name]
    target = config.EXTERNAL_DIR / name
    if target.is_dir() and any(target.iterdir()):
        print(f"[repo] {name}: present")
        return target
    url = f"https://github.com/{owner_repo}/archive/{sha}.zip"
    print(f"[repo] {name}: downloading {owner_repo}@{sha[:7]}")
    try:
        r = requests.get(url, timeout=120)
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
            top = zf.namelist()[0].split("/")[0]
            tmpdir = config.EXTERNAL_DIR / f"_{name}_tmp"
            zf.extractall(tmpdir)
        shutil.move(str(tmpdir / top), str(target))
        shutil.rmtree(tmpdir, ignore_errors=True)
    except Exception as e:
        # fallback: git clone (if git is installed)
        print(f"  zip download failed ({e}); trying git clone ...")
        import subprocess
        shutil.rmtree(target, ignore_errors=True)
        subprocess.run(["git", "clone", f"https://github.com/{owner_repo}.git", str(target)], check=True)
        subprocess.run(["git", "-C", str(target), "checkout", "-q", sha], check=False)
    print(f"[repo] {name}: -> {target}")
    return target


def unzip_to(zip_path: Path, dest: Path) -> None:
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest)


# ---------------------------------------------------------------------------
# components
# ---------------------------------------------------------------------------
def setup_bisenet():
    fetch_repo("face-parsing")
    bb = config.BISENET_BACKBONE
    for url in [f"https://github.com/yakhyo/face-parsing/releases/download/v0.0.1/{bb}.pt",
                f"https://github.com/yakhyo/face-parsing/releases/download/weights/{bb}.pt"]:
        if download(url, config.BISENET_WEIGHTS, min_bytes=1_000_000):
            break


def setup_stargan():
    fetch_repo("stargan")
    if config.STARGAN_CKPT.is_file():
        print("  [skip] StarGAN 200000-G.ckpt present")
        return
    z = config.STARGAN_CKPT.parent / "celeba-128x128-5attrs.zip"
    if download(dropbox("https://www.dropbox.com/s/7e966qq0nlxwte4/celeba-128x128-5attrs.zip?dl=0"),
                z, min_bytes=1_000_000):
        unzip_to(z, z.parent)
        z.unlink(missing_ok=True)
        # the zip may contain the ckpt directly or in a subfolder
        if not config.STARGAN_CKPT.is_file():
            for p in z.parent.rglob("200000-G.ckpt"):
                shutil.move(str(p), str(config.STARGAN_CKPT))
                break
    print("  StarGAN G:", "OK" if config.STARGAN_CKPT.is_file() else "MISSING")


def setup_simswap():
    fetch_repo("SimSwap")
    download("https://github.com/neuralchen/SimSwap/releases/download/1.0/arcface_checkpoint.tar",
             config.SIMSWAP_ARC, min_bytes=1_000_000)
    if not config.SIMSWAP_GEN.is_file():
        z = config.SIMSWAP_DIR / "checkpoints.zip"
        if download("https://github.com/neuralchen/SimSwap/releases/download/1.0/checkpoints.zip",
                    z, min_bytes=1_000_000):
            unzip_to(z, config.SIMSWAP_DIR / "checkpoints")
            z.unlink(missing_ok=True)
            if not config.SIMSWAP_GEN.is_file():   # handle checkpoints/checkpoints/people nesting
                for p in (config.SIMSWAP_DIR / "checkpoints").rglob("latest_net_G.pth"):
                    if "people" in p.parts and p.stat().st_size > 1e6:
                        config.SIMSWAP_GEN.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(p, config.SIMSWAP_GEN)
                        break
    from deepfake_defense.simswap_model import patch_simswap_repo
    patch_simswap_repo()
    print("  SimSwap ArcFace:", "OK" if config.SIMSWAP_ARC.is_file() else "MISSING",
          "| generator:", "OK" if config.SIMSWAP_GEN.is_file() else "MISSING")


def setup_attgan():
    fetch_repo("AttGAN-PyTorch")
    from deepfake_defense.attgan_model import extract_zips, find_experiment
    extract_zips()
    exp, ck = find_experiment()
    if exp is None:
        import gdown
        print(f"  downloading AttGAN pretrained folder via gdown:\n  {config.ATTGAN_DRIVE_FOLDER}")
        try:
            kw = dict(url=config.ATTGAN_DRIVE_FOLDER, output=str(config.ATTGAN_OUT_DIR), quiet=False)
            try:
                gdown.download_folder(remaining_ok=True, **kw)   # gdown 4.x / 5.x
            except TypeError:
                gdown.download_folder(**kw)                      # gdown >= 6 (no remaining_ok)
        except Exception as e:
            print("  !! gdown failed:", e)
        extract_zips()
        exp, ck = find_experiment()
    print("  AttGAN:", f"OK ({exp})" if exp else
          "MISSING -> manual: open http://bit.ly/attgan-pretrain, download 128_shortcut1_inject1_none, "
          f"put it in {config.ATTGAN_OUT_DIR}")


def setup_starganv2():
    fetch_repo("stargan-v2")
    download(dropbox("https://www.dropbox.com/s/96fmei6c93o8b8t/100000_nets_ema.ckpt?dl=0"),
             config.SGV2_CKPT, min_bytes=1_000_000)
    download(dropbox("https://www.dropbox.com/s/tjxpypwpt38926e/wing.ckpt?dl=0"),
             config.SGV2_WING, min_bytes=1_000_000)
    download(dropbox("https://www.dropbox.com/s/91fth49gyb7xksk/celeba_lm_mean.npz?dl=0"),
             config.SGV2_LM, min_bytes=100)


def _zip_member(url: str, zip_name: str, members: dict) -> None:
    """Download a release zip once and extract only `members` {basename: dest}."""
    if all(d.is_file() and d.stat().st_size > 1_000_000 for d in members.values()):
        print(f"  [skip] {', '.join(members)} present")
        return
    z = config.INSW_DIR / zip_name
    if download(url, z, min_bytes=1_000_000):
        with zipfile.ZipFile(z) as zf:
            for n in zf.namelist():
                b = n.split("/")[-1]
                if b in members and not members[b].is_file():
                    with zf.open(n) as src, open(members[b], "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    print(f"  extracted {b}")
        z.unlink(missing_ok=True)


def setup_inswapper():
    """Section 26: InSwapper (held-out swapper) + its SCRFD detector + its ArcFace (w600k_r50),
    and ArcFace R100 (glintr100) for the in-loop identity ensemble. Research use only."""
    config.INSW_DIR.mkdir(parents=True, exist_ok=True)
    download("https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/inswapper_128.onnx",
             config.INSW_SWAPPER, min_bytes=100_000_000)
    _zip_member("https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip", "buffalo_l.zip",
                {"det_10g.onnx": config.INSW_DET, "w600k_r50.onnx": config.INSW_REC})
    _zip_member("https://github.com/deepinsight/insightface/releases/download/v0.7/antelopev2.zip", "antelopev2.zip",
                {"glintr100.onnx": config.GLINT_R100})


def report() -> bool:
    from deepfake_defense.attgan_model import find_experiment
    checks = {
        "BiSeNet weights": config.BISENET_WEIGHTS.is_file(),
        "StarGAN G (200000-G.ckpt)": config.STARGAN_CKPT.is_file(),
        "SimSwap ArcFace": config.SIMSWAP_ARC.is_file(),
        "SimSwap generator": config.SIMSWAP_GEN.is_file(),
        "AttGAN experiment": find_experiment()[0] is not None,
        "StarGAN v2 ckpt": config.SGV2_CKPT.is_file(),
        "StarGAN v2 wing.ckpt": config.SGV2_WING.is_file(),
        "StarGAN v2 celeba_lm_mean.npz": config.SGV2_LM.is_file(),
        "InSwapper inswapper_128.onnx (Sec 26)": config.INSW_SWAPPER.is_file(),
        "InSwapper det_10g.onnx (Sec 26)": config.INSW_DET.is_file(),
        "InSwapper w600k_r50.onnx (Sec 26)": config.INSW_REC.is_file(),
        "ArcFace glintr100.onnx (Sec 26)": config.GLINT_R100.is_file(),
    }
    print("\n" + "=" * 60)
    for k, ok in checks.items():
        print(f"  {'OK     ' if ok else 'MISSING'}  {k}")
    print("=" * 60)
    return all(checks.values())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=COMPONENTS, default=None)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if not a.check:
        for comp in (a.only or COMPONENTS):
            print(f"\n### {comp}")
            try:
                globals()[f"setup_{comp}"]()
            except Exception as e:
                print(f"  !! {comp} failed: {type(e).__name__}: {e}")
    ok = report()
    print("All set." if ok else "Some items are missing -- see README 'If a download fails'.")
