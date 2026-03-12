import os
from urllib.parse import quote

import httpx
import streamlit as st


API_BASE = os.environ.get("MEMORY_AGENT_URL", "http://localhost:8888")


def get_json(path: str) -> dict:
    response = httpx.get(f"{API_BASE}{path}", timeout=30)
    response.raise_for_status()
    return response.json()


def post_json(path: str, payload: dict | None = None) -> dict:
    response = httpx.post(f"{API_BASE}{path}", json=payload or {}, timeout=120)
    response.raise_for_status()
    return response.json()


st.set_page_config(page_title="Local Memory Agent", layout="wide")
st.title("Local-First Always-On Memory Agent")

with st.sidebar:
    st.write(f"API: `{API_BASE}`")
    if st.button("Refresh status"):
        st.rerun()
    try:
        status = get_json("/status")
        st.json(status)
    except Exception as exc:
        st.error(f"Status unavailable: {exc}")

query_tab, ingest_tab, browse_tab, consolidate_tab = st.tabs(
    ["Query", "Ingest", "Browse Memories", "Consolidate"]
)

with query_tab:
    question = st.text_area("Ask a question", height=120, placeholder="What themes have come up this week?")
    if st.button("Run query", type="primary"):
        if not question.strip():
            st.warning("Enter a question first.")
        else:
            try:
                result = get_json(f"/query?q={quote(question)}")
                st.subheader("Answer")
                st.write(result.get("answer", ""))
                st.caption(", ".join(result.get("sources", [])))
            except Exception as exc:
                st.error(f"Query failed: {exc}")

with ingest_tab:
    source = st.text_input("Source", value="dashboard")
    text = st.text_area("Text to ingest", height=220)
    if st.button("Ingest text"):
        if not text.strip():
            st.warning("Enter text first.")
        else:
            try:
                result = post_json("/ingest", {"text": text, "source": source})
                st.success(f"Stored memory #{result['id']}")
                st.json(result)
            except Exception as exc:
                st.error(f"Ingest failed: {exc}")

with browse_tab:
    try:
        data = get_json("/memories")
        memories = data.get("memories", [])
        consolidations = data.get("consolidations", [])
        st.subheader("Memories")
        st.write(f"{len(memories)} records")
        for memory in memories:
            with st.expander(f"Memory #{memory['id']} | {memory['summary'][:80]}"):
                st.json(memory)
                if st.button(f"Delete memory #{memory['id']}", key=f"delete-{memory['id']}"):
                    result = post_json("/delete", {"memory_id": memory["id"]})
                    st.write(result)
                    st.rerun()
        st.subheader("Consolidations")
        st.write(f"{len(consolidations)} records")
        for consolidation in consolidations:
            with st.expander(f"Consolidation #{consolidation['id']}"):
                st.json(consolidation)
    except Exception as exc:
        st.error(f"Failed to load memories: {exc}")

with consolidate_tab:
    if st.button("Run consolidation now", type="primary"):
        try:
            result = post_json("/consolidate")
            st.json(result)
        except Exception as exc:
            st.error(f"Consolidation failed: {exc}")

    if st.button("Clear all memories and consolidations"):
        try:
            result = post_json("/clear")
            st.write(result)
            st.rerun()
        except Exception as exc:
            st.error(f"Clear failed: {exc}")
