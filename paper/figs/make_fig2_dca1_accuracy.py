#!/usr/bin/env python3
"""Regenerate fig2_dca1_accuracy.pdf with embedded TrueType (Type 42) fonts, not Type 3.

SPIE wants all fonts embedded and prefers scalable (Type 1 / TrueType) over Type 3 bitmap
fonts. Matplotlib's default PDF backend embeds Type 3; setting pdf.fonttype = 42 switches to
subsetted TrueType, which is scalable and SPIE-compliant. Numbers are the public DCA1 results
(n = 34, expert ground truth): in-distribution FR-UNet split vs the fully out-of-distribution
setting. Run from this directory:  <python-with-matplotlib> make_fig2_dca1_accuracy.py
"""
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42   # TrueType (scalable), NOT Type 3
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
import numpy as np

labels = ["FR-UNet", "DeepSA", "Frangi", "Fusion"]
indist = [0.783, 0.661, 0.487, 0.744]   # standard split (FR-UNet in-distribution)
ood    = [0.706, 0.661, 0.487, 0.697]   # all out-of-distribution
best_ood = 0.706                         # best single unseen method (dashed reference)

x = np.arange(len(labels))
w = 0.38
fig, ax = plt.subplots(figsize=(5.2, 2.6))
b1 = ax.bar(x - w / 2, indist, w, label="FR-UNet in-distribution", color="#7ba7d0")
b2 = ax.bar(x + w / 2, ood, w, label="all out of distribution", color="#e0a267")
ax.axhline(best_ood, ls="--", lw=1.0, color="#c23b3b")
for bars, vals in ((b1, indist), (b2, ood)):
    for rect, v in zip(bars, vals):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.012, f"{v:.2f}",
                ha="center", va="bottom", fontsize=7)
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("Dice vs ground truth")
ax.set_title("DCA1 public benchmark (n=34, expert GT)", fontsize=10)
ax.set_ylim(0, 0.9)
ax.legend(fontsize=7, loc="upper right", framealpha=0.9)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
fig.tight_layout()
fig.savefig("fig2_dca1_accuracy.pdf")
print("wrote fig2_dca1_accuracy.pdf")
