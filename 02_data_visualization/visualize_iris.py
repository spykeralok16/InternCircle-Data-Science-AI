from pathlib import Path
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.datasets import load_iris
out=Path("outputs"); out.mkdir(exist_ok=True); sns.set_theme(style="whitegrid")
b=load_iris(as_frame=True); df=b.frame; df["species"]=df.target.map(dict(enumerate(b.target_names))); df=df.drop(columns="target")
df.to_csv(out/"iris.csv",index=False)
plt.figure(); sns.barplot(data=df,x="species",y="petal length (cm)",errorbar=None); plt.title("Mean petal length by species"); plt.tight_layout(); plt.savefig(out/"bar.png"); plt.close()
plt.figure(); sns.scatterplot(data=df,x="sepal length (cm)",y="petal length (cm)",hue="species"); plt.tight_layout(); plt.savefig(out/"scatter.png"); plt.close()
df.select_dtypes("number").hist(figsize=(10,7)); plt.tight_layout(); plt.savefig(out/"histograms.png"); plt.close()
long=df.melt(id_vars="species",var_name="measurement",value_name="cm")
plt.figure(figsize=(10,5)); sns.boxplot(data=long,x="measurement",y="cm",hue="species"); plt.xticks(rotation=20); plt.tight_layout(); plt.savefig(out/"boxplots.png"); plt.close()
plt.figure(); sns.heatmap(df.select_dtypes("number").corr(),annot=True,cmap="coolwarm"); plt.tight_layout(); plt.savefig(out/"heatmap.png"); plt.close()
print("Five charts saved in outputs/")
