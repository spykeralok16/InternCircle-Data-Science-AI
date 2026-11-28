import pandas as pd
from pathlib import Path
URL="https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"
out=Path("outputs"); out.mkdir(exist_ok=True)
df=pd.read_csv(URL)
print(df.head()); df.info(); print(df.describe(include="all").T)
print("Missing values:\n",df.isna().sum()); print("Duplicates:",df.duplicated().sum())
clean=df.drop_duplicates().copy()
for c in clean.select_dtypes("number"): clean[c]=clean[c].fillna(clean[c].median())
for c in clean.select_dtypes(include=["object","category"]):
    m=clean[c].mode()
    clean[c]=clean[c].fillna(m.iloc[0] if not m.empty else "Unknown")
clean.to_csv(out/"titanic_cleaned.csv",index=False)
for col in ["sex","class","embark_town"]:
    t=clean.groupby(col,dropna=False)["survived"].agg(["count","mean"])
    print("\\nSurvival by",col,"\\n",t); t.to_csv(out/f"survival_by_{col}.csv")
