"""Prints the changed answers read by eye: all of the small kinds, 70 short names drawn at random, and all that were won."""
import pandas as pd
e = pd.read_csv("changed.csv", keep_default_na=False).query("dose > 0")
l = e[e.change == "lost"]; s = l.kind.str.startswith("short")
for n, t in (("LOST, small kinds", l[~s]), ("LOST, short names, 70 of %d" % s.sum(), l[s].sample(70, random_state=4)), ("WON", e[e.change == "won"])):
    print("##", n, len(t))
    for r in t.sort_values(["kind", "model", "dose"]).itertuples():
        print(f"{r.kind[:22]:22}|{r.model[:3]} {r.dose:>3}|{r.group[:12]:12}|{r.intact[:34]} -> {r.four_bits[:60]}")
