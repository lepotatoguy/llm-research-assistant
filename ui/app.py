import requests
import streamlit as st

st.set_page_config(page_title="LLM Research Assistant", layout="wide")
st.title("LLM Research Assistant")
st.caption("Ask about LLM efficiency papers or Open LLM Leaderboard benchmarks")

ROUTE_ICON = {"document": "🔵", "table": "🟢", "hybrid": "🟠"}

question = st.text_input(
    "Your question",
    placeholder="e.g. What does FlashAttention-2 improve over FlashAttention?",
)

if st.button("Ask") and question:
    with st.spinner("Thinking..."):
        try:
            resp = requests.post(
                "http://localhost:8000/query",
                json={"question": question},
                timeout=60,
            ).json()
            icon = ROUTE_ICON.get(resp["route"], "")
            st.markdown(f"**Route:** {icon} `{resp['route']}`")
            st.markdown("---")
            st.markdown(resp["answer"])
            st.markdown(f"**Sources:** {', '.join(resp['sources'])}")
        except requests.exceptions.ConnectionError:
            st.error("Cannot reach FastAPI backend. Run `make run` in another terminal.")
        except Exception as e:
            st.error(f"Error: {e}")
