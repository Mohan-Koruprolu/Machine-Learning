"""Persistent PostgreSQL/pgvector retrieval, with an offline lexical embedding baseline."""
import hashlib
import math
import os
import re
import urllib.request
import json
import psycopg
from psycopg.rows import dict_row

DIM=256
def embedding(text):
    model=os.getenv("OLLAMA_EMBED_MODEL")
    if model:
        body=json.dumps({"model":model,"input":text,"dimensions":DIM}).encode()
        url=os.getenv("OLLAMA_URL","http://127.0.0.1:11434")+"/api/embed"
        req=urllib.request.Request(url,data=body,headers={"Content-Type":"application/json"})
        with urllib.request.urlopen(req,timeout=20) as res:
            vec=json.load(res)["embeddings"][0]
        if len(vec)!=DIM or not all(math.isfinite(x) for x in vec):
            raise ValueError("Invalid embedding dimension or value")
        return vec
    # Stable signed feature hashing; not a neural semantic model.
    vec=[0.0]*DIM
    for token in re.findall(r"[a-z0-9]+",text.lower()):
        raw=hashlib.blake2b(token.encode(),digest_size=8).digest()
        n=int.from_bytes(raw,"big")
        vec[n%DIM]+=1 if n>>63 else -1
    norm=math.sqrt(sum(x*x for x in vec))
    return [x/(norm or 1) for x in vec]

def literal(vec):
    return "["+",".join(str(float(x)) for x in vec)+"]"

def model_id():
    return os.getenv("OLLAMA_EMBED_MODEL") or "hash-v1"

def connection():
    return psycopg.connect(os.environ["DATABASE_URL"],row_factory=dict_row,connect_timeout=5,
                           options="-c statement_timeout=10000")

def init():
    with connection() as db:
        db.execute("CREATE EXTENSION IF NOT EXISTS vector")
        db.execute("""CREATE TABLE IF NOT EXISTS knowledge(
          source text NOT NULL, chunk integer NOT NULL, body text NOT NULL,
          model text NOT NULL, embedding vector(256) NOT NULL,
          PRIMARY KEY(source,chunk,model))""")
        db.execute("CREATE INDEX IF NOT EXISTS knowledge_fts ON knowledge USING gin(to_tsvector('simple',body))")
        db.execute("CREATE INDEX IF NOT EXISTS knowledge_hnsw ON knowledge USING hnsw(embedding vector_cosine_ops)")

def chunks(text,size=120,overlap=20):
    if not 0<=overlap<size:
        raise ValueError("invalid chunk parameters")
    words=text.split()
    for start in range(0,len(words),size-overlap):
        yield " ".join(words[start:start+size])
        if start+size>=len(words):
            break

def index(source,text):
    docs=[(source,i,body,model_id(),literal(embedding(body))) for i,body in enumerate(chunks(text))]
    with connection() as db:
        db.execute("DELETE FROM knowledge WHERE source=%s AND model=%s",(source,model_id()))
        with db.cursor() as cur:
            cur.executemany("INSERT INTO knowledge VALUES(%s,%s,%s,%s,%s::vector)",docs)

def search(question,k=5):
    k=min(max(int(k),1),20)
    vec=literal(embedding(question))
    with connection() as db:
        db.execute("SET TRANSACTION READ ONLY")
        rows=db.execute("""WITH sem AS (
          SELECT source,chunk,body,1-(embedding <=> %s::vector) AS similarity,
          row_number() over (ORDER BY embedding <=> %s::vector) AS rank
          FROM knowledge WHERE model=%s AND embedding <=> %s::vector < 0.95
          ORDER BY embedding <=> %s::vector LIMIT 40
        ), lex AS (
          SELECT source,chunk,body, row_number() over (ORDER BY
          ts_rank(to_tsvector('simple',body),plainto_tsquery('simple',%s)) DESC,source,chunk) AS rank
          FROM knowledge WHERE model=%s AND to_tsvector('simple',body) @@ plainto_tsquery('simple',%s)
          LIMIT 40
        ), combined AS (
          SELECT source,chunk,body,1.0/(60+rank) AS score FROM sem
          UNION ALL SELECT source,chunk,body,1.0/(60+rank) FROM lex
        ) SELECT source,chunk,body AS text,sum(score)::float AS score FROM combined
        GROUP BY source,chunk,body ORDER BY score DESC,source,chunk LIMIT %s""",
        (vec,vec,model_id(),vec,vec,question,model_id(),question,k)).fetchall()
    return [{**row,"source":f"{row['source']}#{row['chunk']}","retrieval_mode":model_id()} for row in rows]
