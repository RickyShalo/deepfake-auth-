"""Plot fixed-threshold detector performance on the common scored images at each severity."""
import json
import os
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR",str(Path(__file__).resolve().parents[2]/".runtime/development/mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

OUT=Path(__file__).resolve().parents[2]/"results/comparison"
conditions=json.loads((OUT/"metrics.json").read_text())["corruptions"]
families=sorted({k.split("/")[0] for k in conditions if k!="clean/0"})
fig,axes=plt.subplots(5,3,figsize=(12,14),sharex=True,sharey=True)
for ax,family in zip(axes.flat,families):
    series=[conditions["clean/0"]]+[conditions[f"{family}/{i}"] for i in (1,2,3)]
    for model,color,label in (("prototype","#007367","Prototype"),("main","#874282","Main")):
        for measure,style in (("recall","-"),("fpr","--")):
            ax.plot(range(4),[r[model+"_matched"][measure] for r in series],style,color=color,
                    marker="o",markersize=3,linewidth=1.7,label=label+" "+("recall" if measure=="recall" else "false-positive rate"))
    ax.set_title(family.replace("_"," ").capitalize(),fontsize=11)
    ax.set_xticks(range(4));ax.set_ylim(-.035,1.04);ax.set_yticks([0,.5,1])
    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0));ax.grid(alpha=.2)
fig.suptitle("Synthetic recall and real-image false positives under corruption",fontsize=17,y=.984)
handles,labels=axes.flat[0].get_legend_handles_labels()
fig.legend(handles,labels,loc="upper center",bbox_to_anchor=(.5,.966),ncol=4,frameon=False)
fig.supxlabel("Severity (0 = clean)")
fig.tight_layout(rect=(.025,.025,1,.935))
fig.savefig(OUT/"paired-corruptions.png",dpi=150)
plt.close(fig)
