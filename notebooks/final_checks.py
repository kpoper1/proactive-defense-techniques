# Final sanity checks on all batch CSVs (runs on the LAPTOP, on the downloaded files).
import pandas as pd
import os
H = os.environ.get("RESULTS_DIR", "results/")
MODELS = ("stargan", "fpgan", "aggan", "simswap", "ghost", "inswapper")
print("=== 1. Row status (anything not 'ok' = a source or run that failed) ===")
for m in MODELS:
    for st in ("main", "pilot"):
        try:
            B = pd.read_csv(H + f"{m}_batch_{st}.csv").drop_duplicates("key", keep="last")
        except FileNotFoundError:
            print(f"  {m:9s} {st:5s}: FILE MISSING"); continue
        print(f"  {m:9s} {st:5s}: {len(B):5d} rows {B['status'].value_counts().to_dict()}")

print("\n=== 2. Visibility rule (face PSNR >= 33 dB, LPIPS <= 0.05): rows that break it ===")
for m in MODELS:
    for st in ("main", "pilot"):
        try:
            B = pd.read_csv(H + f"{m}_batch_{st}.csv").drop_duplicates("key", keep="last")
        except FileNotFoundError:
            continue
        B = B[B["status"] == "ok"]
        bad = B[(B["psnr"] < 33.0 - 1e-6) | (B["lpips"] > 0.05 + 1e-6)]
        msg = "none" if bad.empty else bad.groupby(["tech", "cond"]).size().to_dict()
        print(f"  {m:9s} {st:5s}: PSNR min {B['psnr'].min():.2f} | LPIPS max {B['lpips'].max():.3f} | breaking: {msg}")

print("\n=== 3. InSwapper CONTROL columns inside the SimSwap / GHOST batches ===")
for m in ("simswap", "ghost"):
    for st in ("main", "pilot"):
        B = pd.read_csv(H + f"{m}_batch_{st}.csv").drop_duplicates("key", keep="last")
        print(f"  {m:9s} {st:5s}: insw_status {B['insw_status'].astype(str).value_counts().to_dict()}")

print("\n=== 4. InSwapper protected_fail by condition (detector evasion, or chance?) ===")
for st in ("main", "pilot"):
    B = pd.read_csv(H + f"inswapper_batch_{st}.csv").drop_duplicates("key", keep="last")
    print(f"  {st:5s}:", B[B["insw_status"] == "protected_fail"].groupby("cond").size().to_dict())