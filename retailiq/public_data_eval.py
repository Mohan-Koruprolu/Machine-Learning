"""Evaluate CSV ingestion and aggregate correctness against an independent CSV oracle."""
import argparse
import csv
import json
import statistics
import time
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import warehouse
import vector_store as vs

def read(root,part):
    with (root/f"olist_{part}_dataset.csv").open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def evaluate(root,limit):
    raw_orders=read(root,"orders")
    raw_payments=read(root,"order_payments")
    payment_totals=defaultdict(Decimal)
    for p in raw_payments:
        payment_totals[p["order_id"]]+=Decimal(p["payment_value"])
    selected=[o for o in raw_orders if o["order_status"]=="delivered" and o["order_delivered_customer_date"]
              and o["order_estimated_delivery_date"] and o["order_id"] in payment_totals][:limit]
    expected=defaultdict(int)
    for o in selected:
        expected[o["order_purchase_timestamp"][:7]]+=int((payment_totals[o["order_id"]]*100).quantize(Decimal("1"),rounding=ROUND_HALF_UP))
    start=time.perf_counter()
    warehouse.initialize()
    ingested=warehouse.olist(root,limit)
    ingestion_seconds=time.perf_counter()-start
    actual={r["month"]:round(r["revenue"]*100) for r in warehouse.query("revenue")["rows"]}
    durations=[]
    for _ in range(10):
        t=time.perf_counter()
        warehouse.query("revenue")
        durations.append((time.perf_counter()-t)*1000)
    return {"source":"Olist Brazilian E-Commerce Public Dataset (local CSVs)",
            "ingestion":ingested,"expected_orders":len(selected),
            "aggregate_exact":actual==dict(expected),"monthly_groups":len(expected),
            "ingestion_seconds":round(ingestion_seconds,3),
            "median_query_ms":round(statistics.median(durations),3),
            "notes":"Real-data import/aggregate smoke test; no retrieval ground truth or LLM accuracy claimed. Currency is BRL."}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--limit",type=int,default=2500)
    args=p.parse_args()
    report=evaluate(args.root,args.limit)
    print(json.dumps(report,indent=2))
    if not report["aggregate_exact"] or report["ingestion"]["orders"]!=report["expected_orders"] or not report["expected_orders"]:
        raise SystemExit(1)
