"""Sensitivity to the number of phase realizations and to individual halos."""

from summarize import *

p = pd.concat([collect("phase"), collect("more")], ignore_index=True)
rows = []
for ch in ["P", "Y"]:
    for model in ["r5"] if ch == "P" else ["r5", "sectors"]:
        for t in (5, 10):
            d = p[p.channel == ch]
            g = d[d.kind == "grid"]
            base = rate(g, t, model)[2]
            for tag in ["phase", "local"]:
                sub = d[d.kind == tag]
                n = int(sub.draw.max() + 1)
                for i, j in [(0, n), (0, n // 2), (n // 2, n)]:
                    a = sub[(sub.draw >= i) & (sub.draw < j)]
                    r = rate(a, t, model)[2]
                    rows.append(
                        [
                            ch,
                            model,
                            t,
                            tag,
                            i,
                            j - 1,
                            round(a["obs" + str(t)].sum() * 1e4),
                            r,
                            base / r,
                        ]
                    )
d = pd.DataFrame(
    rows, columns="channel fit threshold surrogate first last hits R relative".split()
)
d.to_csv("draw_check.csv", index=False)
print(d[d.threshold == 10].round(4).to_string(index=False))
