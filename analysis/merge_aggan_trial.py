"""Combine the AGGAN trials into one folder for the trial figure (no model is run).

Run from the project root:
    .\\.venv\\Scripts\\python.exe notebooks\\merge_aggan_trial.py

laptop trial  outputs\\hq\\aggan_batch_trial\\        lab, lab3, rgb, dct, pv_rgb
server trial  outputs\\hq\\aggan_batch_trial_server\\ dct_p, pv_rgb_p (downloaded, SHA-256 checked)
Result: outputs\\hq\\aggan_batch_trial_server\\ holds the photos of all techniques, and
aggan_batch_trial_server.csv holds, for every technique, the rows of the run its photos come from.
The laptop files are only copied, never changed.
"""
import shutil, sys
from pathlib import Path
import pandas as pd

HQ = Path("outputs/hq")
LAP, SRV = HQ / "aggan_batch_trial", HQ / "aggan_batch_trial_server"
LAP_CSV, SRV_CSV = HQ / "aggan_batch_trial.csv", HQ / "aggan_batch_trial_server.csv"
STEM = "011910"
TECHS = ["lab", "lab3", "rgb", "dct", "pv_rgb", "dct_p", "pv_rgb_p"]

for p in (LAP / "protected", SRV / "protected", LAP_CSV, SRV_CSV):
    if not p.exists(): sys.exit(f"missing {p}")

def photos(folder):
    return {p.name for p in (folder / "protected").glob(f"{STEM}_*.png")}

# server photos = those not copied from the laptop (a copied photo is byte-identical to the laptop's);
# this also works after an earlier run of this script
def same(n):
    lp = LAP / "protected" / n
    return lp.is_file() and lp.read_bytes() == (SRV / "protected" / n).read_bytes()
srv_before = {n for n in photos(SRV) if not same(n)}
print("server photos:", sorted(srv_before))
copied = []
for name in sorted(photos(LAP) - srv_before):
    shutil.copy2(LAP / "protected" / name, SRV / "protected" / name); copied.append(name)
print(f"copied {len(copied)} laptop photos:", copied)

lap, srv = pd.read_csv(LAP_CSV), pd.read_csv(SRV_CSV)
orig = SRV_CSV.with_suffix(".server_only.csv")
if not orig.exists():
    srv.to_csv(orig, index=False)        # keep the original server CSV
base = pd.read_csv(orig)                  # re-run safe: always start from the original server CSV

def tech_of(df):
    for c in ("tech", "technique", "space"):
        if c in df.columns: return df[c].astype(str)
    # otherwise parse it from the key / file name: longest technique name that appears
    col = "key" if "key" in df.columns else df.columns[0]
    def f(v):
        v = str(v); hits = [t for t in TECHS if f"_{t}_" in v or v.endswith(f"_{t}") or f"_{t}." in v]
        return max(hits, key=len) if hits else ""
    return df[col].map(f)

# the MAE numbers must come from the same run as the photo shown: a technique whose photos are
# the server's takes the server rows, every other technique takes the laptop rows
srv_techs = sorted({n[len(STEM) + 1:].rsplit("_", 1)[0] for n in srv_before})
print("techniques taken from the server run:", srv_techs)
lt, st = tech_of(lap), tech_of(base)
both = pd.concat([lap[~lt.isin(srv_techs)], base[st.isin(srv_techs)]], ignore_index=True)
if "key" in both.columns:
    both = both.drop_duplicates("key", keep="last")
both.to_csv(SRV_CSV, index=False)
print(f"CSV: {int((~lt.isin(srv_techs)).sum())} laptop rows + {int(st.isin(srv_techs).sum())} server rows "
      f"-> {len(both)} rows in {SRV_CSV.name}")
print("rows per technique:", tech_of(both).value_counts().reindex(TECHS).fillna(0).astype(int).to_dict())

print("\nwhite-box photos now in", SRV / "protected")
have = photos(SRV)
for t in TECHS:
    conds = [c for c in ("noise", "blackbox", "whitebox") if f"{STEM}_{t}_{c}.png" in have]
    print(f"  {t:9s} {'OK ' if 'whitebox' in conds else 'MISSING'}  {conds}")
