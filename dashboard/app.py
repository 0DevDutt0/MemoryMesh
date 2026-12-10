"""
MemoryMesh Streamlit Dashboard

Requires the API server running at http://localhost:8000
Start with: streamlit run dashboard/app.py
"""

from __future__ import annotations

import math

import plotly.graph_objects as go
import requests
import streamlit as st

API_BASE = "http://localhost:8000/v1"

st.set_page_config(
    page_title="MemoryMesh",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Sidebar navigation ──────────────────────────────────────────────────────

st.sidebar.title("🧠 MemoryMesh")
st.sidebar.caption("Persistent memory for AI agents")

page = st.sidebar.radio(
    "Navigate",
    ["Search Explorer", "Memory Graph", "Compression Monitor", "Decay Visualizer"],
)

st.sidebar.divider()

# Server health check
try:
    r = requests.get("http://localhost:8000/health", timeout=2)
    if r.status_code == 200:
        st.sidebar.success("API server online")
    else:
        st.sidebar.error(f"API returned {r.status_code}")
except Exception:
    st.sidebar.error("API server offline — start with:\nuvicorn memorymesh.api.main:app")


def _agent_id_input(key: str = "agent_id") -> str:
    return st.text_input("Agent ID", value="default-agent", key=key)


# ── Page 1: Search Explorer ──────────────────────────────────────────────────

if page == "Search Explorer":
    st.title("🔍 Search Explorer")
    st.caption("Test hybrid semantic retrieval interactively.")

    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        query = st.text_input("Query", placeholder="What does the user prefer?")
    with col2:
        agent_id = _agent_id_input("se_agent")
    with col3:
        session_id = st.text_input("Session ID", placeholder="All sessions")

    read_only = st.checkbox(
        "Read-only search",
        value=True,
        help="Preview results without logging access or refreshing retention.",
    )

    with st.expander("Weight tuning"):
        c1, c2, c3 = st.columns(3)
        sem_w = c1.slider("Semantic", 0.0, 1.0, 0.5, 0.05)
        rec_w = c2.slider("Retention", 0.0, 1.0, 0.3, 0.05)
        imp_w = c3.slider("Importance", 0.0, 1.0, 0.2, 0.05)
        k = st.slider("Results (k)", 1, 50, 10)
        min_score = st.slider("Min score", 0.0, 1.0, 0.0, 0.01)
        mem_type = st.selectbox(
            "Filter by type", ["(any)", "episodic", "semantic", "procedural", "preference"]
        )

    if st.button("Search", type="primary") and query:
        payload: dict = {
            "query": query,
            "agent_id": agent_id,
            "session_id": session_id or None,
            "read_only": read_only,
            "k": k,
            "min_score": min_score,
            "semantic_weight": sem_w,
            "recency_weight": rec_w,
            "importance_weight": imp_w,
            "include_compressed": True,
        }
        if mem_type != "(any)":
            payload["memory_type"] = mem_type

        try:
            resp = requests.post(f"{API_BASE}/memories/search", json=payload, timeout=10)
            resp.raise_for_status()
            results = resp.json()
        except Exception as exc:
            st.error(f"Search failed: {exc}")
            results = []

        if not results:
            st.info("No results found.")
        else:
            for r in results:
                m = r["memory"]
                score_pct = round(r["score"] * 100, 1)
                badge = {"episodic": "🕐", "semantic": "📚", "procedural": "⚙️", "preference": "❤️"}
                icon = badge.get(m["memory_type"], "📝")

                with st.container(border=True):
                    col_a, col_b = st.columns([5, 1])
                    with col_a:
                        st.markdown(f"**{icon} Rank #{r['rank']}** — `{m['memory_type']}` — ID: `{m['id'][:8]}…`")
                        if m["is_compressed"]:
                            st.caption("_(compressed)_")
                        st.write(m["content"])
                    with col_b:
                        st.metric("Score", f"{score_pct}%")
                        st.caption(f"imp={m['importance']:.2f} | acc={m['access_count']}")

    st.divider()
    st.subheader("Store a new memory")
    with st.form("store_form"):
        content = st.text_area("Content")
        mc1, mc2, mc3 = st.columns(3)
        store_agent = mc1.text_input("Agent ID", value="default-agent")
        store_type = mc2.selectbox("Type", ["episodic", "semantic", "procedural", "preference"])
        store_imp = mc3.slider("Importance", 0.0, 1.0, 0.5)
        store_session = st.text_input("Session ID (optional)", key="store_session")
        submitted = st.form_submit_button("Store memory")

    if submitted and content:
        try:
            r2 = requests.post(
                f"{API_BASE}/memories/",
                json={
                    "content": content,
                    "agent_id": store_agent,
                    "session_id": store_session or None,
                    "memory_type": store_type,
                    "importance": store_imp,
                },
                timeout=10,
            )
            r2.raise_for_status()
            st.success(f"Stored memory `{r2.json()['id']}`")
        except Exception as exc:
            st.error(f"Failed: {exc}")


# ── Page 2: Memory Graph ──────────────────────────────────────────────────────

elif page == "Memory Graph":
    st.title("🕸️ Memory Graph")
    st.caption("Semantic relationship network for an agent's memories.")

    col1, col2, col3 = st.columns(3)
    with col1:
        g_agent = _agent_id_input("graph_agent")
    with col2:
        threshold = st.slider("Edge threshold (cosine sim)", 0.5, 1.0, 0.8, 0.01)
    with col3:
        st.write("")
        st.write("")
        go_btn = st.button("Build graph", type="primary")

    if go_btn:
        try:
            resp = requests.post(
                f"{API_BASE}/memories/agent/{g_agent}/graph",
                params={"threshold": threshold},
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            st.error(f"Failed to fetch graph data: {exc}")
            data = {"nodes": [], "edges": []}

        nodes = data.get("nodes", [])
        edges = data.get("edges", [])

        if not nodes:
            st.info("No memories found for this agent.")
        else:
            st.info(f"{len(nodes)} nodes · {len(edges)} edges (threshold ≥ {threshold})")

            try:
                from pyvis.network import Network

                net = Network(height="600px", width="100%", bgcolor="#0e1117", font_color="white")
                net.set_options("""
                {
                  "physics": {"stabilization": {"iterations": 100}},
                  "edges": {"color": {"inherit": false}, "smooth": false}
                }
                """)

                type_colors = {
                    "episodic": "#4dabf7",
                    "semantic": "#69db7c",
                    "procedural": "#ffa94d",
                    "preference": "#f783ac",
                }

                for node in nodes:
                    size = 10 + node["importance"] * 30
                    color = type_colors.get(node["type"], "#adb5bd")
                    label = node["label"]
                    title = f"<b>{node['type'].upper()}</b><br>{node['content']}<br>importance: {node['importance']:.2f}<br>decay: {node['decay_score']:.3f}"
                    net.add_node(
                        node["id"],
                        label=label[:30],
                        title=title,
                        color=color,
                        size=size,
                    )

                for edge in edges:
                    net.add_edge(
                        edge["source"],
                        edge["target"],
                        value=edge["weight"],
                        title=f"sim={edge['weight']:.3f}",
                    )

                html = net.generate_html()
                import streamlit.components.v1 as components
                components.html(html, height=620, scrolling=False)

            except ImportError:
                st.warning("pyvis not installed — showing table instead")
                st.dataframe(
                    [{"id": n["id"][:12], "label": n["label"], "type": n["type"],
                      "importance": n["importance"]} for n in nodes]
                )

            with st.expander("Legend"):
                for t, c in type_colors.items():
                    st.markdown(f"<span style='color:{c}'>●</span> {t}", unsafe_allow_html=True)


# ── Page 3: Compression Monitor ───────────────────────────────────────────────

elif page == "Compression Monitor":
    st.title("🗜️ Compression Monitor")
    st.caption("Track what got compressed and when.")

    col1, col2 = st.columns([2, 1])
    with col2:
        log_limit = st.number_input("Max log entries", 10, 1000, 100)

    if st.button("Refresh log", type="primary"):
        st.session_state["comp_log"] = None

    try:
        resp = requests.get(f"{API_BASE}/compress/log", params={"limit": log_limit}, timeout=10)
        resp.raise_for_status()
        log = resp.json()
    except Exception as exc:
        st.error(f"Failed to fetch log: {exc}")
        log = []

    if not log:
        st.info("No compressions recorded yet.")
    else:
        st.metric("Total compressions", len(log))

        model_counts: dict[str, int] = {}
        for entry in log:
            model_counts[entry.get("model_used", "unknown")] = (
                model_counts.get(entry.get("model_used", "unknown"), 0) + 1
            )

        col_a, col_b = st.columns(2)
        for model, count in model_counts.items():
            col_a.metric(f"Model: {model}", count)

        timeline_fig = go.Figure()
        dates = [e["compressed_at"][:10] for e in log]
        from collections import Counter
        date_counts = Counter(dates)
        sorted_dates = sorted(date_counts)
        timeline_fig.add_trace(
            go.Bar(x=sorted_dates, y=[date_counts[d] for d in sorted_dates], name="Compressions")
        )
        timeline_fig.update_layout(
            title="Compression Timeline",
            xaxis_title="Date",
            yaxis_title="Count",
            template="plotly_dark",
            height=300,
        )
        st.plotly_chart(timeline_fig, use_container_width=True)

        st.subheader("Recent compressions")
        for entry in log[:20]:
            with st.expander(f"`{entry['memory_id'][:12]}…` — {entry['compressed_at'][:19]}"):
                st.caption(f"Model: **{entry['model_used']}**")
                st.write("**Original content:**")
                st.write(entry["original_content"])

    st.divider()
    st.subheader("Manual compression")
    trig_col1, trig_col2 = st.columns(2)
    with trig_col1:
        if st.button("Run auto-compression now"):
            try:
                r2 = requests.post(f"{API_BASE}/compress/trigger", timeout=60)
                r2.raise_for_status()
                st.success(str(r2.json()))
            except Exception as exc:
                st.error(f"Failed: {exc}")
    with trig_col2:
        t2_agent = st.text_input("Agent ID for tier-2", value="default-agent")
        if st.button("Run tier-2 cluster merge"):
            try:
                r3 = requests.post(f"{API_BASE}/compress/agent/{t2_agent}/tier2", timeout=60)
                r3.raise_for_status()
                st.success(str(r3.json()))
            except Exception as exc:
                st.error(f"Failed: {exc}")


# ── Page 4: Decay Visualizer ──────────────────────────────────────────────────

elif page == "Decay Visualizer":
    st.title("📉 Decay Visualizer")
    st.caption("Ebbinghaus forgetting curves per memory type.")

    col1, col2, col3 = st.columns(3)
    with col1:
        importance = st.slider("Importance", 0.0, 1.0, 0.5, 0.05)
    with col2:
        access_count = st.slider("Access count", 0, 50, 5)
    with col3:
        decay_rate = st.slider("Decay rate (λ)", 0.01, 0.5, 0.1, 0.01)

    max_days = st.slider("Time horizon (days)", 7, 365, 90)

    type_multipliers = {"episodic": 1.0, "preference": 2.5, "semantic": 2.0, "procedural": 3.0}
    type_colors = {
        "episodic": "#4dabf7",
        "semantic": "#69db7c",
        "procedural": "#ffa94d",
        "preference": "#f783ac",
    }

    fig = go.Figure()
    days = list(range(0, max_days + 1))

    for mem_type, multiplier in type_multipliers.items():
        S = (1.0 / decay_rate) * multiplier * (1.0 + importance) * (
            1.0 + math.log1p(access_count) * 0.5
        )
        retention = [math.exp(-d / S) for d in days]
        fig.add_trace(
            go.Scatter(
                x=days,
                y=retention,
                mode="lines",
                name=mem_type,
                line={"color": type_colors[mem_type], "width": 2},
            )
        )

    fig.add_hline(y=0.5, line_dash="dash", line_color="gray", annotation_text="50% retention")
    fig.update_layout(
        title=f"Retention curves (importance={importance}, accesses={access_count}, λ={decay_rate})",
        xaxis_title="Days since last access",
        yaxis_title="Retention score (decay_score)",
        yaxis={"range": [0, 1]},
        template="plotly_dark",
        height=500,
        legend={"orientation": "h", "y": -0.2},
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Stability table")
    rows_data = []
    for mem_type, multiplier in type_multipliers.items():
        S = (1.0 / decay_rate) * multiplier * (1.0 + importance) * (
            1.0 + math.log1p(access_count) * 0.5
        )
        half_life = S * math.log(2)
        rows_data.append({
            "type": mem_type,
            "stability_S": round(S, 1),
            "half_life_days": round(half_life, 1),
            "7d_retention": f"{math.exp(-7 / S) * 100:.1f}%",
            "30d_retention": f"{math.exp(-30 / S) * 100:.1f}%",
            "90d_retention": f"{math.exp(-90 / S) * 100:.1f}%",
        })
    st.dataframe(rows_data, use_container_width=True)

    st.divider()
    st.subheader("Live memory decay scores")
    dv_agent = _agent_id_input("decay_agent")
    if st.button("Load memories"):
        try:
            resp = requests.get(
                f"{API_BASE}/memories/agent/{dv_agent}", params={"limit": 50}, timeout=10
            )
            resp.raise_for_status()
            mems = resp.json()
        except Exception as exc:
            st.error(f"Failed: {exc}")
            mems = []

        if mems:
            mem_fig = go.Figure()
            for m in mems:
                icon = {"episodic": "🕐", "semantic": "📚", "procedural": "⚙️", "preference": "❤️"}
                label = f"{icon.get(m['memory_type'], '📝')} {m['content'][:30]}…"
                mem_fig.add_trace(
                    go.Bar(
                        x=[label],
                        y=[m["decay_score"]],
                        marker_color=type_colors.get(m["memory_type"], "#adb5bd"),
                        showlegend=False,
                    )
                )
            mem_fig.update_layout(
                title=f"Current decay scores — agent: {dv_agent}",
                yaxis={"range": [0, 1], "title": "Decay score"},
                template="plotly_dark",
                height=400,
            )
            st.plotly_chart(mem_fig, use_container_width=True)
