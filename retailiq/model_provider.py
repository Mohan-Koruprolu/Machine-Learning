"""Optional model providers: local Ollama or Amazon Bedrock Converse."""
import json
import os
import urllib.request

def structured(prompt):
    if os.getenv("BEDROCK_MODEL_ID"):
        import boto3
        from botocore.config import Config
        client=boto3.client("bedrock-runtime",config=Config(connect_timeout=5,read_timeout=30,retries={"max_attempts":1}))
        result=client.converse(modelId=os.environ["BEDROCK_MODEL_ID"],
          messages=[{"role":"user","content":[{"text":prompt+"\nReturn only a JSON object."}]}],
          inferenceConfig={"temperature":0,"maxTokens":256})
        text="".join(part.get("text","") for part in result["output"]["message"]["content"])
        return json.loads(text)
    model=os.getenv("OLLAMA_MODEL")
    if not model:
        return None
    body=json.dumps({"model":model,"prompt":prompt,"format":"json","stream":False,
                     "options":{"temperature":0}}).encode()
    request=urllib.request.Request(os.getenv("OLLAMA_URL","http://127.0.0.1:11434")+"/api/generate",
               data=body,headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(request,timeout=30) as response:
        return json.loads(json.load(response)["response"])

def select(prompt,allowed,limit=5):
    try:
        obj=structured(prompt)
        values=obj.get("tools",[]) if isinstance(obj,dict) else []
        if isinstance(values,list):
            return list(dict.fromkeys(x for x in values if isinstance(x,str) and x in allowed))[:limit]
    except Exception:
        # No credentials, network failures, malformed model output: safe offline fallback.
        return []
    return []
