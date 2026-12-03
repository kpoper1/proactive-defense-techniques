# Merge the pv_rgb_p redo into the editor results. Originals are never modified.
#   reads   outputs/hq/<m>_batch|ssim|jpeg_<stage>.csv          (original)
#           outputs/hq/pvp_redo/<m>_batch|ssim|jpeg_<stage>.csv (redo)
#   writes  outputs/hq/merged/<m>_batch|ssim|jpeg_<stage>.csv   (same names, same columns)
# A redone (image, tech, cond) replaces the original rows for that triple; everything else is copied.
import pandas as pd, sys
from pathlib import Path

H = Path("/workspace/DeepfakeDefense/outputs/hq") if len(sys.argv) < 2 else Path(sys.argv[1])
R, M = H / "pvp_redo", H / "merged"
M.mkdir(exist_ok=True)
EDITORS, SWAPPERS, STAGES = ("stargan", "aggan", "fpgan"), ("simswap", "ghost", "inswapper"), ("main", "pilot")
EXPECT = {("stargan", "main"): 150, ("stargan", "pilot"): 150, ("aggan", "main"): 100, ("aggan", "pilot"): 100}
TRI = ["image", "tech", "cond"]
problems = []


def ok_batch(p):
    d = pd.read_csv(p).drop_duplicates("key", keep="last")
    return d


def merge_file(orig, redo, out, by, redo_filter=None):
    o = pd.read_csv(orig)
    if not redo.is_file():
        o.to_csv(out, index=False); return 0, len(o)
    r = pd.read_csv(redo)
    if redo_filter is not None:
        r = redo_filter(r)
    rk = set(map(tuple, r[by].astype(str).values))
    keep = ~o[by].astype(str).apply(tuple, axis=1).isin(rk)
    m = pd.concat([o[keep], r.reindex(columns=o.columns)], ignore_index=True)
    m.to_csv(out, index=False)
    return len(rk), len(m)


print("=== 1. batch CSVs ===")
for m in EDITORS:
    for st in STAGES:
        o_p, r_p = H / f"{m}_batch_{st}.csv", R / f"{m}_batch_{st}.csv"
        if not r_p.is_file():
            ok_batch(o_p).to_csv(M / o_p.name, index=False)
            print(f"{m:8s} {st:5s}: no redo file, copied unchanged")
            if (m, st) in EXPECT:
                problems.append(f"{m} {st}: redo file missing")
            continue
        o, r = ok_batch(o_p), ok_batch(r_p)
        bad = r[r["status"] != "ok"]
        if len(bad):
            problems.append(f"{m} {st}: {len(bad)} redo rows not ok ({bad['status'].value_counts().to_dict()})")
        r = r[r["status"] == "ok"]
        miss = set(r["key"]) - set(o["key"])
        if miss:
            problems.append(f"{m} {st}: {len(miss)} redo keys not in the original (e.g. {sorted(miss)[:2]})")
        m_ = pd.concat([o[~o["key"].isin(set(r["key"]))], r.reindex(columns=o.columns)], ignore_index=True)
        m_.to_csv(M / o_p.name, index=False)
        exp = EXPECT.get((m, st))
        note = "" if exp is None else (" OK" if len(r) == exp else f" EXPECTED {exp}")
        if exp is not None and len(r) != exp:
            problems.append(f"{m} {st}: {len(r)} rows replaced, expected {exp}")
        print(f"{m:8s} {st:5s}: {len(r):3d} rows replaced{note} | {len(o)} -> {len(m_)} rows "
              f"| by cond {r['cond'].value_counts().to_dict()}")

print("\n=== 2. Step 9 CSVs (SSIM, JPEG) ===")
for m in EDITORS:
    for st in STAGES:
        for kind in ("ssim", "jpeg"):
            o_p, r_p = H / f"{m}_{kind}_{st}.csv", R / f"{m}_{kind}_{st}.csv"
            if not o_p.is_file():
                print(f"{m:8s} {st:5s} {kind}: original missing, skipped"); continue
            n, tot = merge_file(o_p, r_p, M / o_p.name, TRI)
            print(f"{m:8s} {st:5s} {kind}: {n:3d} (image, tech, cond) replaced -> {tot} rows")
            rb = R / f"{m}_batch_{st}.csv"
            if rb.is_file():
                b = ok_batch(rb); b = b[b["status"] == "ok"]
                need = set(map(tuple, b[TRI].astype(str).values))
                if r_p.is_file():
                    have = set(map(tuple, pd.read_csv(r_p)[TRI].astype(str).values))
                    if need - have:
                        problems.append(f"{m} {st} {kind}: {len(need - have)} redone rows have no Step 9 rows")
                else:
                    problems.append(f"{m} {st} {kind}: Step 9 redo file missing")

print("\n=== 3. consistency: pv_rgb_p must now be the SAME variant everywhere ===")
rows = []
for m in EDITORS + SWAPPERS:
    for st in STAGES:
        p = (M if m in EDITORS else H) / f"{m}_batch_{st}.csv"
        if not p.is_file():
            continue
        d = ok_batch(p); d = d[(d["status"] == "ok") & d["tech"].isin(["pv_rgb", "pv_rgb_p"])]
        if m in SWAPPERS:
            d = d.drop_duplicates(TRI)
        for (t, c), g in d.groupby(["tech", "cond"]):
            rows.append(dict(model=m, stage=st, tech=t, cond=c, n=len(g), psnr=g["psnr"].mean(),
                             psnr_min=g["psnr"].min(), lpips=g["lpips"].mean()))
T = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(T.pivot_table(index=["tech", "cond"], columns="model", values="psnr").round(2)
      .reindex(columns=list(EDITORS + SWAPPERS)).to_string())
pp = T[(T["tech"] == "pv_rgb_p")]
low = pp[((pp["cond"] != "noise") & (pp["psnr"] < 34.8)) | ((pp["cond"] == "noise") & (pp["psnr"] < 34.0))]
for r in low.itertuples():
    problems.append(f"pv_rgb_p still looks full-budget: {r.model} {r.stage} {r.cond} PSNR {r.psnr:.2f}")
T.to_csv(M / "pvp_consistency.csv", index=False)

print("\n=== 4. pv_rgb_p protection: before vs after (pooled main + pilot, per-source mean) ===")
KEY = {"stargan": "star_inloop_mae", "aggan": "ed_inloop_mae", "fpgan": "ed_inloop_mae"}
SUC = {"stargan": "star_success", "aggan": "ed_success", "fpgan": "ed_success"}
for m in EDITORS:
    out = []
    for lab, D in (("before", H), ("after", M)):
        d = pd.concat([ok_batch(D / f"{m}_batch_{st}.csv") for st in STAGES], ignore_index=True)
        d = d[(d["status"] == "ok") & (d["tech"].isin(["pv_rgb", "pv_rgb_p"]))]
        g = d.groupby(["tech", "cond"]).agg(n=("image", "nunique"), psnr=("psnr", "mean"),
                                            mae=(KEY[m], "mean"), success=(SUC[m], "mean"))
        g.columns = pd.MultiIndex.from_product([[lab], g.columns]); out.append(g)
    print(f"\n{m}  ({KEY[m]})\n" + pd.concat(out, axis=1).round(4).to_string())

print("\n=== RESULT ===")
if problems:
    print("PROBLEMS:"); [print("  -", p) for p in problems]
else:
    print("ALL CHECKS PASSED. Use outputs/hq/merged/ for every editor table (StarGAN, AGGAN, FPGAN).")
