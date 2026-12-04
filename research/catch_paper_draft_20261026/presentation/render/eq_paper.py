from pathlib import Path
PRESENTATION = Path(__file__).resolve().parent.parent
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["mathtext.fontset"] = "cm"
EQ = {
  "eq1_paper": r"$y_{S,j} = W h_j + b$",
  "eq2_paper": r"$\min_{W,\,b}\ \sum_{j=1}^{N} \left\Vert W h_j + b - y_{T,j} \right\Vert_2^{2} + \alpha \left\Vert W \right\Vert_F^{2}$",
}
for k, tex in EQ.items():
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, tex, fontsize=30, color="#111111")
    fig.savefig(str(PRESENTATION / "fig" / f"{k}.png"), dpi=300, bbox_inches="tight", pad_inches=0.04, transparent=True)
    print(k)
