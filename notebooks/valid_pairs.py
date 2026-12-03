import pandas as pd
H = "E:/Thesis/DeepfakeDefense/outputs/hq_server/"
bl = lambda s: s.map({True: 1, False: 0, "True": 1, "False": 0, 1.0: 1, 0.0: 0})
for subj, m in (("simswap", "sim"), ("ghost", "ghost"), ("inswapper", "insw")):
    for st in ("main", "pilot"):
        B = pd.read_csv(H + f"{subj}_batch_{st}.csv").drop_duplicates("key", keep="last")
        B = B[B["status"] == "ok"]
        s = B[f"{m}_status"].astype(str)
        ok = B[s == "ok"]
        rate = ok.groupby("cond")[f"{m}_blocked"].apply(lambda x: bl(x).mean()).round(3).to_dict()
        print(f"{subj:9s} {st:5s}: {len(B)} pairs | valid {len(ok)} ({100*len(ok)/len(B):.0f}%) | "
              f"{s.value_counts().to_dict()} | block rate on valid pairs: {rate}")