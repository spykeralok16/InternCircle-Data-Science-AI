from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
out=Path("outputs"); data=Path("data"); out.mkdir(exist_ok=True); data.mkdir(exist_ok=True)
rng=np.random.default_rng(42); n=2500; products=["Notebook","Headphones","Bottle","Backpack","Mouse","Keyboard"]
price={"Notebook":4.5,"Headphones":28,"Bottle":12,"Backpack":35,"Mouse":16,"Keyboard":24}
p=rng.choice(products,n); df=pd.DataFrame({"OrderID":[f"O{i}" for i in range(n)],"CustomerID":rng.choice([f"C{x}" for x in range(1001,1251)],n),"OrderDate":pd.Timestamp("2025-01-01")+pd.to_timedelta(rng.integers(0,365,n),unit="D"),"Product":p,"Quantity":rng.integers(1,6,n),"UnitPrice":[price[x] for x in p],"Region":rng.choice(["North","South","East","West"],n)})
df["Revenue"]=df.Quantity*df.UnitPrice; df["YearMonth"]=df.OrderDate.dt.to_period("M").astype(str); df["Weekday"]=df.OrderDate.dt.day_name()
cust=df.groupby("CustomerID").agg(orders=("OrderID","nunique"),total_spend=("Revenue","sum"),last_order=("OrderDate","max"))
cust["recency_days"]=(df.OrderDate.max()+pd.Timedelta(days=1)-cust.last_order).dt.days
cust["segment"]=np.where(cust.orders>=12,"Frequent",np.where(cust.total_spend>=cust.total_spend.quantile(.75),"High Value","Regular"))
monthly=df.pivot_table(index="YearMonth",values="Revenue",aggfunc="sum")
category=df.pivot_table(index="Product",values="Revenue",aggfunc="sum").sort_values("Revenue",ascending=False)
region=df.pivot_table(index="Region",values="Revenue",aggfunc="sum").sort_values("Revenue",ascending=False)
df.to_csv(out/"orders.csv",index=False); cust.to_csv(out/"customer_metrics.csv"); monthly.to_csv(out/"monthly_revenue.csv"); category.to_csv(out/"product_revenue.csv"); region.to_csv(out/"region_revenue.csv")
monthly.plot(marker="o",legend=False,title="Monthly Revenue (Synthetic Data)"); plt.tight_layout(); plt.savefig(out/"monthly_trend.png")
print("Synthetic transactions:",len(df),"Revenue:",round(df.Revenue.sum(),2)); print(category); print(region)
