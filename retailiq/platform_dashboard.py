"""Dashboard backed by the authenticated API; no direct database access."""
import os
import json
import requests
import streamlit as st

st.set_page_config(page_title="RetailIQ | Platform",layout="wide")
st.title("RetailIQ — Enterprise Analytics")
st.caption("Authenticated API · LangGraph · PostgreSQL/pgvector")
url=os.getenv("API_URL","http://127.0.0.1:8000")
key=st.sidebar.text_input("API token",value=os.getenv("APP_API_KEY",""),type="password")
question=st.text_area("Business question","Why did sales decline? Any delivery complaints?")
payload={"question":question}
if st.button("Investigate",type="primary",disabled=payload is None):
    try:
        res=requests.post(url+"/v1/investigate",json=payload,headers={"Authorization":"Bearer "+key},timeout=90)
        res.raise_for_status()
        st.session_state["report"]=res.json()
    except (requests.RequestException,ValueError) as exc:
        st.error(str(exc))
if "report" in st.session_state:
    report=st.session_state["report"]
    a,b=st.columns(2)
    a.metric("Elapsed (ms)",report["elapsed_ms"])
    b.metric("Graph steps",len(report["trace"]))
    st.write("Execution trace",report["trace"])
    for line in report["answer"]:
        st.write(line)
    for item in report["evidence"]:
        with st.expander(item["source"]):
            if "rows" in item:
                st.dataframe(item["rows"])
            else:
                st.write(item["text"])
    st.warning(report["warning"])
    st.json(report)
