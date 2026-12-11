"""Draws the methodology flow diagram (figures/fig0_methodology.png): 6 steps in 2 rows."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

steps = [
    ("1. Literature", "Google Scholar\n8 verified sources\n5-point matrix"),
    ("2. Synthesis", "Research gap\n1 RQ + 4 SQs\nH1-H4"),
    ("3. Data", "Official: DIU survey\nN = 311 (Mendeley)\nSynthetic: N = 2,500"),
    ("4. Cleaning", "Labels, providers,\nmissing, duplicates,\nconstruct scores"),
    ("5. Analysis", "Chi-square, ANOVA,\nKruskal-Wallis, Tukey,\ncorrelation, OLS"),
    ("6. Output", "Charts, Streamlit\ndashboard, IEEE\nreport, slides"),
]
colors = ["#1f4e79", "#2e75b6", "#2f8f5b", "#c55a11", "#7030a0", "#404040"]

fig, ax = plt.subplots(figsize=(7.2, 5.0))
ax.set_xlim(0, 7.2)
ax.set_ylim(0, 5.0)
ax.axis("off")

w, h, gapx = 2.0, 1.75, 0.4
pos = [(0.2 + c * (w + gapx), 2.75) for c in range(3)] + \
      [(0.2 + c * (w + gapx), 0.35) for c in (2, 1, 0)]       # second row runs right to left
for (head, body), c, (x, y) in zip(steps, colors, pos):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03", fc="white", ec=c, lw=2))
    ax.add_patch(FancyBboxPatch((x, y + h - 0.45), w, 0.45, boxstyle="round,pad=0.03", fc=c, ec=c, lw=2))
    ax.text(x + w / 2, y + h - 0.225, head, ha="center", va="center", color="white",
            fontsize=12, fontweight="bold")
    ax.text(x + w / 2, y + (h - 0.45) / 2, body, ha="center", va="center", fontsize=10.5)

arrow = dict(arrowstyle="-|>", lw=2, color="#555555")
for i in range(2):                                            # row 1: left to right
    x, y = pos[i]
    ax.annotate("", xy=(x + w + gapx - 0.04, y + 0.65), xytext=(x + w + 0.04, y + 0.65), arrowprops=arrow)
x, y = pos[2]                                                 # down from step 3 to step 4
ax.annotate("", xy=(x + w / 2, pos[3][1] + h + 0.06), xytext=(x + w / 2, y - 0.06), arrowprops=arrow)
for i in (3, 4):                                              # row 2: right to left
    x, y = pos[i]
    ax.annotate("", xy=(x - gapx + 0.04, y + 0.65), xytext=(x - 0.04, y + 0.65), arrowprops=arrow)

ax.set_title("Research methodology: MFS use by age group and occupation", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("figures/fig0_methodology.png", dpi=220, bbox_inches="tight")
print("saved figures/fig0_methodology.png")
