"""Optional local Streamlit dashboard. Start with streamlit run dashboard.py."""
import os
from pathlib import Path
import streamlit as st
from engine import seed, investigate, audit

st.set_page_config(page_title="RetailIQ | Data intelligence",page_icon="📊",layout="wide")
st.title("RetailIQ")
st.caption("Evidence-first enterprise analytics · synthetic retail data")
db=Path("retail.sqlite3")
seed(db)
with st.sidebar:
    st.header("Investigation settings")
    model=st.text_input("Optional local Ollama model",value=os.getenv("OLLAMA_MODEL",""))
    st.caption("Leave blank for the deterministic offline planner.")
    st.info("Queries are allow-listed and read-only. Do not enter sensitive data.")
examples=["Why did sales decline? Any delivery complaints?","Which region has late delivery?",
          "Reviews about damaged package","Show product category performance"]
example=st.selectbox("Example investigations",examples)
question=st.text_area("Ask about your data",value=example,max_chars=1000)
if st.button("Investigate",type="primary"):
    try:
        with st.spinner("Routing and collecting evidence"):
            result=investigate(db,question,model or None)
            audit("audit.jsonl",result)
            st.session_state["result"]=result
    except (ValueError,OSError) as exc:
        st.error(str(exc))
if "result" in st.session_state:
    result=st.session_state["result"]
    a,b,c=st.columns(3)
    a.metric("Tools",len(result["tools"]))
    b.metric("Evidence sources",len(result["evidence"]))
    c.metric("Elapsed",f'{result["elapsed_ms"]} ms')
    st.subheader(result["question"])
    for line in result["answer"]:
        st.write(line)
    st.warning(result["warning"])
    for item in result["evidence"]:
        with st.expander(item["source"],expanded=True):
            if "rows" in item:
                st.code(item["sql"],language="sql")
                st.dataframe(item["rows"],use_container_width=True)
                if item["source"]=="query:revenue":
                    st.line_chart(item["rows"],x="month",y="revenue")
            else:
                st.write(item["text"])
                st.caption(f'Retrieval score {item["score"]}')
    st.download_button("Export investigation JSON",__import__("json").dumps(result,indent=2),"investigation.json")
