"""Warehouse ingestion, including optional Olist CSV files and persistent review index."""
import argparse
import csv
import os
import sqlite3
import tempfile
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import engine
import vector_store as vs

def initialize():
    vs.init()
    with vs.connection() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS orders(
          id text PRIMARY KEY, month text NOT NULL, region text NOT NULL,
          category text NOT NULL, revenue_cents bigint NOT NULL, late integer NOT NULL CHECK(late IN(0,1)))""")
        db.execute("CREATE INDEX IF NOT EXISTS orders_month ON orders(month)")

def replace(orders, reviews):
    # Stage embeddings before transaction; no partially ingested dataset on model failure.
    model=vs.model_id()
    vectors=[(source,i,body,model,vs.literal(vs.embedding(body)))
             for source,text in reviews for i,body in enumerate(vs.chunks(text))]
    with vs.connection() as db:
        db.execute("SELECT pg_advisory_xact_lock(483210)")
        db.execute("DELETE FROM orders")
        db.execute("DELETE FROM knowledge WHERE source LIKE 'review:%'")
        with db.cursor() as cur:
            cur.executemany("INSERT INTO orders VALUES(%s,%s,%s,%s,%s,%s)",orders)
            cur.executemany("INSERT INTO knowledge VALUES(%s,%s,%s,%s,%s::vector)",vectors)
    return {"orders":len(orders),"reviews":len(reviews),"chunks":len(vectors),"model":model}

def synthetic():
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"orders.sqlite"
        engine.seed(path)
        with sqlite3.connect(path) as db:
            orders=db.execute("SELECT * FROM orders").fetchall()
            reviews=db.execute("SELECT id,body FROM reviews").fetchall()
    return replace([(str(i),m,r,c,p,l) for i,m,r,c,p,l in orders],
                   [("review:"+str(i),body) for i,body in reviews])

def rows(root,name):
    with (root/("olist_"+name+"_dataset.csv")).open(encoding="utf-8-sig",newline="") as f:
        yield from csv.DictReader(f)

def olist(root,limit=10000):
    customers={r["customer_id"]:r["customer_state"] for r in rows(root,"customers")}
    payments=defaultdict(Decimal)
    for r in rows(root,"order_payments"):
        payments[r["order_id"]]+=Decimal(r["payment_value"])
    # One order-level category. Multi-item orders use first item category, explicitly documented.
    products={r["product_id"]:r.get("product_category_name") or "unknown" for r in rows(root,"products")}
    categories={}
    for r in rows(root,"order_items"):
        categories.setdefault(r["order_id"],products.get(r["product_id"],"unknown"))
    orders=[]
    for r in rows(root,"orders"):
        i=r["order_id"]
        if r["order_status"]!="delivered" or not r["order_delivered_customer_date"] or not r["order_estimated_delivery_date"] or i not in payments:
            continue
        cents=int((payments[i]*100).quantize(Decimal("1"),rounding=ROUND_HALF_UP))
        orders.append((i,r["order_purchase_timestamp"][:7],customers.get(r["customer_id"],"unknown"),
                       categories.get(i,"unknown"),cents,int(r["order_delivered_customer_date"][:10]>r["order_estimated_delivery_date"][:10])))
        if len(orders)>=limit:
            break
    selected={x[0] for x in orders}
    reviews={}
    for r in rows(root,"order_reviews"):
        text=r.get("review_comment_message","").strip()
        if r["order_id"] in selected and text:
            # Exclude obvious email/phone patterns; public review text may still contain PII.
            import re
            text=re.sub(r"[\w.+-]+@[\w.-]+\.\w+|(?:\+?\d[\d ()-]{7,}\d)","[redacted]",text)
            reviews["review:"+r["review_id"]]=text[:8000]
    return replace(orders,list(reviews.items()))

def query(name):
    sql,args=engine.QUERIES[name]
    with vs.connection() as db:
        db.execute("SET TRANSACTION READ ONLY")
        return {"source":"query:"+name,"sql":sql,"rows":[{k:float(v) if isinstance(v,Decimal) else v for k,v in row.items()} for row in db.execute(sql,args).fetchall()]}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--olist",type=Path)
    p.add_argument("--limit",type=int,default=10000)
    p.add_argument("--if-empty",action="store_true",help="Skip initialization if warehouse contains orders")
    a=p.parse_args()
    initialize()
    if a.if_empty:
        with vs.connection() as db:
            if db.execute("SELECT 1 FROM orders LIMIT 1").fetchone():
                print({"status":"already initialized"})
                raise SystemExit(0)
    print(olist(a.olist,a.limit) if a.olist else synthetic())
