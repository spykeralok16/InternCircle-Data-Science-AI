from pathlib import Path
import joblib, pandas as pd, matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score,classification_report,ConfusionMatrixDisplay
out=Path("outputs"); art=Path("artifacts"); out.mkdir(exist_ok=True); art.mkdir(exist_ok=True)
d=load_breast_cancer(as_frame=True); X,y=d.data,d.target
Xt,Xv,yt,yv=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
m=DecisionTreeClassifier(max_depth=4,min_samples_leaf=3,random_state=42).fit(Xt,yt); pred=m.predict(Xv)
print("Accuracy:",accuracy_score(yv,pred)); report=classification_report(yv,pred,target_names=d.target_names); print(report); (out/"classification_report.txt").write_text(report)
ConfusionMatrixDisplay.from_predictions(yv,pred,display_labels=d.target_names); plt.tight_layout(); plt.savefig(out/"confusion_matrix.png")
imp=pd.Series(m.feature_importances_,index=X.columns).sort_values(ascending=False); imp.head(12).sort_values().plot.barh(); plt.tight_layout(); plt.savefig(out/"feature_importance.png")
joblib.dump({"model":m,"feature_names":list(X.columns),"target_names":list(d.target_names),"defaults":X.median().to_dict()},art/"decision_tree_model.joblib")
