"""Small deterministic acceptance benchmark; not an independent production evaluation."""
import json
import statistics
import tempfile
from pathlib import Path
from engine import seed, investigate
CASES = [
 ("How did revenue change?", {"revenue"}, "query:revenue"),
 ("Which region has late delivery?", {"regions","delivery"}, "query:delivery"),
 ("Show product category performance", {"categories"}, "query:categories"),
 ("Customer reviews about damaged package", {"reviews"}, "review:"),
 ("Why did sales decline? Any delivery complaints?", {"revenue","delivery","reviews"}, "review:"),
 ("What is the weather?", set(), None),
]
def evaluate():
    rows=[]
    with tempfile.TemporaryDirectory() as directory:
        path=Path(directory)/"retail.db"
        seed(path)
        for question,expected,prefix in CASES:
            result=investigate(path,question)
            correct=set(result["tools"])==expected
            grounded=any(x["source"].startswith(prefix) for x in result["evidence"]) if prefix else not result["evidence"]
            rows.append({"question":question,"route_correct":correct,"evidence_present":grounded,
                         "elapsed_ms":result["elapsed_ms"]})
    return {"cases":rows,"route_accuracy":sum(x["route_correct"] for x in rows)/len(rows),
            "evidence_hit_rate":sum(x["evidence_present"] for x in rows)/len(rows),
            "median_ms":statistics.median(x["elapsed_ms"] for x in rows)}
if __name__=="__main__":
    print(json.dumps(evaluate(),indent=2))
