"""Download an explicitly provided Olist S3 prefix; caller supplies IAM permissions."""
import argparse
import tempfile
from pathlib import Path
from urllib.parse import urlparse
import boto3
import warehouse
NAMES=["customers","order_payments","products","order_items","orders","order_reviews"]
def ingest(uri,limit):
    parsed=urlparse(uri)
    if parsed.scheme!="s3" or not parsed.netloc or parsed.query or parsed.fragment:
        raise ValueError("Expected s3://bucket/prefix")
    client=boto3.client("s3")
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        for name in NAMES:
            file="olist_"+name+"_dataset.csv"
            key="/".join(x for x in [parsed.path.strip("/"),file] if x)
            client.download_file(parsed.netloc,key,str(root/file))
        warehouse.initialize()
        return warehouse.olist(root,limit)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("s3_uri")
    p.add_argument("--limit",type=int,default=10000)
    args=p.parse_args()
    print(ingest(args.s3_uri,args.limit))
