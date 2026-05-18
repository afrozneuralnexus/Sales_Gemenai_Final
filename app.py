"""
Sales Analysis RAG Agent — Streamlit Frontend
Model: gemini-2.0-flash-lite  |  Embeddings: all-MiniLM-L6-v2  |  Vector DB: FAISS
"""

import os
import time
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dotenv import load_dotenv

from utils.rag_engine import SalesRAGEngine
from utils.gemini_llm import GeminiLLM

# ─────────────────────────────────────────────
#  Page config  (must be first Streamlit call)
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Sales Intelligence RAG Agent",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_dotenv()

# ─────────────────────────────────────────────
#  Custom CSS
# ─────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=Inter:wght@300;400;500;600&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    }
    [data-testid="stSidebar"] * { color: #e2e8f0 !important; }
    [data-testid="stSidebar"] .stTextInput > div > div > input {
        background: rgba(255,255,255,0.1) !important;
        border: 1px solid rgba(255,255,255,0.2) !important;
        color: white !important;
        border-radius: 8px;
    }

    /* ── Main header ── */
    .hero-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        color: white;
    }
    .hero-header h1 {
        font-family: 'Syne', sans-serif;
        font-size: 2.2rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .hero-header p { margin: 0.4rem 0 0; opacity: 0.85; font-size: 1rem; }

    /* ── KPI cards ── */
    .kpi-card {
        background: white;
        border-radius: 14px;
        padding: 1.2rem 1.4rem;
        box-shadow: 0 2px 12px rgba(0,0,0,0.07);
        border-left: 5px solid #667eea;
        height: 100%;
    }
    .kpi-label { font-size: 0.78rem; font-weight: 600; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.06em; }
    .kpi-value { font-family: 'Syne', sans-serif; font-size: 1.75rem; font-weight: 700; color: #1e293b; margin: 0.2rem 0 0; }
    .kpi-sub   { font-size: 0.78rem; color: #64748b; margin-top: 0.15rem; }

    /* ── Chat bubbles ── */
    .chat-user {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        border-radius: 18px 18px 4px 18px;
        padding: 0.9rem 1.2rem;
        margin: 0.5rem 0 0.5rem 3rem;
        font-size: 0.93rem;
        line-height: 1.5;
    }
    .chat-ai {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 18px 18px 18px 4px;
        padding: 1rem 1.2rem;
        margin: 0.5rem 3rem 0.5rem 0;
        font-size: 0.93rem;
        line-height: 1.6;
        color: #1e293b;
    }
    .chat-label-user { text-align: right; font-size: 0.72rem; color: #94a3b8; margin-bottom: 2px; }
    .chat-label-ai   { font-size: 0.72rem; color: #94a3b8; margin-bottom: 2px; }

    /* ── Section titles ── */
    .section-title {
        font-family: 'Syne', sans-serif;
        font-size: 1.15rem;
        font-weight: 700;
        color: #1e293b;
        margin: 1.5rem 0 0.75rem;
        padding-bottom: 0.4rem;
        border-bottom: 2px solid #667eea;
        display: inline-block;
    }

    /* ── Tab styling ── */
    .stTabs [data-baseweb="tab-list"] { gap: 6px; }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 0.5rem 1.2rem;
        font-weight: 500;
        background: #f1f5f9;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #667eea, #764ba2) !important;
        color: white !important;
    }

    /* ── Buttons ── */
    .stButton > button {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        border: none;
        border-radius: 10px;
        font-weight: 600;
        padding: 0.5rem 1.5rem;
        transition: opacity 0.2s;
    }
    .stButton > button:hover { opacity: 0.88; color: white; }

    /* ── Suggested question chips ── */
    .chip-container { display: flex; flex-wrap: wrap; gap: 8px; margin: 0.5rem 0 1rem; }
    .chip {
        background: #ede9fe;
        color: #5b21b6;
        border-radius: 50px;
        padding: 0.35rem 0.9rem;
        font-size: 0.8rem;
        font-weight: 500;
        cursor: pointer;
        border: 1px solid #c4b5fd;
        white-space: nowrap;
    }

    /* ── Status badge ── */
    .status-badge {
        display: inline-block;
        padding: 0.25rem 0.7rem;
        border-radius: 50px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .badge-ready   { background: #dcfce7; color: #15803d; }
    .badge-pending { background: #fef9c3; color: #92400e; }

    /* Scrollable chat box */
    .chat-scroll { max-height: 480px; overflow-y: auto; padding-right: 4px; }

    /* hide default streamlit branding */
    footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────
#  Session state initialisation
# ─────────────────────────────────────────────
def init_state():
    defaults = {
        "rag_engine": None,
        "llm": None,
        "chat_history": [],      # list of {"role": "user"|"ai", "content": str}
        "index_built": False,
        "df": None,
        "api_key": os.getenv("GEMINI_API_KEY", ""),
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()

# ─────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────

SAMPLE_QUESTIONS = [
    "What is the total revenue?",
    "Which product generated the most profit?",
    "Who is the top-performing salesperson?",
    "How did revenue trend month over month?",
    "Which region has the highest sales?",
    "What is the profit margin across all sales?",
    "Compare Electronics vs Furniture revenue",
    "Which customer segment drives most revenue?",
]

DEFAULT_CSV = os.path.join(os.path.dirname(__file__), "data", "sales_data.csv")


@st.cache_resource(show_spinner=False)
def build_rag(df_json: str):
    """Build and cache the RAG index (keyed by dataframe content)."""
    engine = SalesRAGEngine()
    df = pd.read_json(df_json, orient="split")
    engine.load_dataframe(df)
    n = engine.build_index()
    return engine, n


def kpi_card(label: str, value: str, sub: str = ""):
    return f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        {"<div class='kpi-sub'>" + sub + "</div>" if sub else ""}
    </div>"""


def render_chat():
    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.markdown('<div class="chat-label-user">You</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="chat-user">{msg["content"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="chat-label-ai">🤖 AI Agent</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="chat-ai">{msg["content"]}</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        "<h2 style='font-family:Syne,sans-serif;font-size:1.4rem;font-weight:800;'>"
        "⚡ RAG Agent Setup</h2>",
        unsafe_allow_html=True,
    )

    # API Key
    st.markdown("#### 🔑 Gemini API Key")
    api_input = st.text_input(
        "API Key",
        value=st.session_state.api_key,
        type="password",
        placeholder="AIza...",
        label_visibility="collapsed",
    )
    if api_input:
        st.session_state.api_key = api_input

    st.divider()

    # Data source
    st.markdown("#### 📂 Data Source")
    data_mode = st.radio(
        "Choose data",
        ["Use sample dataset", "Upload your CSV"],
        label_visibility="collapsed",
    )

    uploaded_file = None
    if data_mode == "Upload your CSV":
        uploaded_file = st.file_uploader(
            "Upload CSV", type=["csv"], label_visibility="collapsed"
        )
        st.caption("Required columns: Date, Region, Product, Category, Salesperson, Units_Sold, Unit_Price, Revenue, Cost, Profit, Customer_Segment")

    st.divider()

    # Build index button
    if st.button("🚀 Build Knowledge Index", use_container_width=True):
        if not st.session_state.api_key:
            st.error("Please enter your Gemini API Key first.")
        else:
            with st.spinner("Loading data and building FAISS index…"):
                try:
                    if data_mode == "Upload your CSV" and uploaded_file:
                        df = pd.read_csv(uploaded_file)
                    else:
                        df = pd.read_csv(DEFAULT_CSV)

                    df_json = df.to_json(orient="split")
                    engine, n_docs = build_rag(df_json)

                    st.session_state.rag_engine = engine
                    st.session_state.df = engine.df
                    st.session_state.llm = GeminiLLM(api_key=st.session_state.api_key)
                    st.session_state.index_built = True
                    st.session_state.chat_history = []
                    st.success(f"✅ Index built! {n_docs} chunks indexed.")
                except Exception as e:
                    st.error(f"Error: {e}")

    # Status
    if st.session_state.index_built:
        st.markdown(
            '<span class="status-badge badge-ready">● Index Ready</span>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<span class="status-badge badge-pending">○ Not Indexed</span>',
            unsafe_allow_html=True,
        )

    st.divider()

    # Clear chat
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.chat_history = []
        if st.session_state.llm:
            st.session_state.llm.clear_history()
        st.rerun()

    st.divider()
    st.markdown(
        "<small style='opacity:0.6;'>Model: gemini-2.0-flash-lite<br>"
        "Embeddings: all-MiniLM-L6-v2<br>Vector DB: FAISS</small>",
        unsafe_allow_html=True,
    )

# ─────────────────────────────────────────────
#  Hero Header
# ─────────────────────────────────────────────
st.markdown(
    """
    <div class="hero-header">
        <h1>📊 Sales Intelligence RAG Agent</h1>
        <p>Ask anything about your sales data — powered by Gemini 2.0 Flash-Lite + FAISS vector retrieval</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────
#  Main Tabs
# ─────────────────────────────────────────────
tab_chat, tab_dashboard, tab_data = st.tabs(["💬 AI Chat", "📈 Dashboard", "🗃️ Raw Data"])

# ══════════════════════════════════════════════
#  TAB 1 — AI Chat
# ══════════════════════════════════════════════
with tab_chat:
    if not st.session_state.index_built:
        st.info(
            "👈 **Get started:** Enter your Gemini API Key in the sidebar, then click **Build Knowledge Index**."
        )
    else:
        # Suggested questions
        st.markdown('<div class="section-title">💡 Suggested Questions</div>', unsafe_allow_html=True)
        cols = st.columns(4)
        for i, q in enumerate(SAMPLE_QUESTIONS):
            with cols[i % 4]:
                if st.button(q, key=f"sq_{i}", use_container_width=True):
                    st.session_state._pending_query = q

        st.divider()

        # Chat history
        st.markdown('<div class="section-title">💬 Conversation</div>', unsafe_allow_html=True)
        if not st.session_state.chat_history:
            st.markdown(
                "<p style='color:#94a3b8;font-size:0.9rem;'>No messages yet. Ask a question below!</p>",
                unsafe_allow_html=True,
            )
        else:
            render_chat()

        st.divider()

        # Input area
        with st.container():
            col_inp, col_btn = st.columns([5, 1])
            with col_inp:
                user_query = st.text_input(
                    "Ask a question",
                    value=getattr(st.session_state, "_pending_query", ""),
                    placeholder="e.g. Which region had the highest profit margin?",
                    label_visibility="collapsed",
                    key="chat_input",
                )
                # Clear pending
                if hasattr(st.session_state, "_pending_query"):
                    del st.session_state._pending_query
            with col_btn:
                send = st.button("Send ➤", use_container_width=True)

        if send and user_query.strip():
            query = user_query.strip()
            # Retrieve context
            with st.spinner("🔍 Retrieving relevant data…"):
                context = st.session_state.rag_engine.build_context(query, top_k=10)

            # Call Gemini
            with st.spinner("🤖 Generating answer…"):
                try:
                    answer = st.session_state.llm.ask(query, context)
                except Exception as e:
                    answer = f"❌ Error from Gemini API: {e}"

            # Update history
            st.session_state.chat_history.append({"role": "user", "content": query})
            st.session_state.chat_history.append({"role": "ai", "content": answer})
            st.rerun()

# ══════════════════════════════════════════════
#  TAB 2 — Dashboard
# ══════════════════════════════════════════════
with tab_dashboard:
    if not st.session_state.index_built:
        st.info("Build the knowledge index first to view the dashboard.")
    else:
        df = st.session_state.df
        kpis = st.session_state.rag_engine.get_kpis()

        # ── KPI row ──
        st.markdown('<div class="section-title">📌 Key Performance Indicators</div>', unsafe_allow_html=True)
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            st.markdown(kpi_card("Total Revenue", f"${kpis['total_revenue']:,.0f}", "All time"), unsafe_allow_html=True)
        with k2:
            st.markdown(kpi_card("Total Profit", f"${kpis['total_profit']:,.0f}", f"Margin {kpis['profit_margin']:.1f}%"), unsafe_allow_html=True)
        with k3:
            st.markdown(kpi_card("Units Sold", f"{kpis['total_units']:,}", "Across all products"), unsafe_allow_html=True)
        with k4:
            st.markdown(kpi_card("Top Salesperson", kpis["top_salesperson"], f"Top Product: {kpis['top_product']}"), unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Charts Row 1 ──
        c1, c2 = st.columns(2)

        with c1:
            st.markdown('<div class="section-title">📅 Monthly Revenue & Profit</div>', unsafe_allow_html=True)
            monthly = st.session_state.rag_engine.get_monthly_trend()
            fig = go.Figure()
            fig.add_trace(go.Bar(name="Revenue", x=monthly["Month"], y=monthly["Revenue"],
                                  marker_color="#667eea", opacity=0.85))
            fig.add_trace(go.Scatter(name="Profit", x=monthly["Month"], y=monthly["Profit"],
                                      mode="lines+markers", line=dict(color="#f59e0b", width=2.5),
                                      marker=dict(size=6)))
            fig.update_layout(
                height=320, legend=dict(orientation="h", y=1.1),
                plot_bgcolor="white", paper_bgcolor="white",
                margin=dict(l=0, r=0, t=20, b=40),
                xaxis=dict(tickangle=-30, tickfont=dict(size=10)),
                yaxis=dict(gridcolor="#f1f5f9"),
            )
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            st.markdown('<div class="section-title">🌍 Revenue by Region</div>', unsafe_allow_html=True)
            region_df = st.session_state.rag_engine.get_region_breakdown()
            fig2 = px.bar(
                region_df, x="Region", y="Revenue",
                color="Profit", color_continuous_scale="Purples",
                text_auto=".2s",
            )
            fig2.update_traces(textfont_size=11, textposition="outside")
            fig2.update_layout(
                height=320, coloraxis_showscale=False,
                plot_bgcolor="white", paper_bgcolor="white",
                margin=dict(l=0, r=0, t=20, b=20),
                yaxis=dict(gridcolor="#f1f5f9"),
            )
            st.plotly_chart(fig2, use_container_width=True)

        # ── Charts Row 2 ──
        c3, c4 = st.columns(2)

        with c3:
            st.markdown('<div class="section-title">📦 Revenue by Product</div>', unsafe_allow_html=True)
            prod_df = st.session_state.rag_engine.get_product_breakdown().sort_values("Revenue", ascending=True)
            fig3 = px.bar(
                prod_df, x="Revenue", y="Product", orientation="h",
                color="Profit", color_continuous_scale="Blues", text_auto=".2s",
            )
            fig3.update_layout(
                height=340, coloraxis_showscale=False,
                plot_bgcolor="white", paper_bgcolor="white",
                margin=dict(l=0, r=0, t=20, b=10),
                xaxis=dict(gridcolor="#f1f5f9"),
            )
            st.plotly_chart(fig3, use_container_width=True)

        with c4:
            st.markdown('<div class="section-title">👥 Sales by Customer Segment</div>', unsafe_allow_html=True)
            seg_df = df.groupby("Customer_Segment")[["Revenue", "Profit"]].sum().reset_index()
            fig4 = px.pie(
                seg_df, names="Customer_Segment", values="Revenue",
                hole=0.45,
                color_discrete_sequence=["#667eea", "#764ba2", "#f59e0b"],
            )
            fig4.update_traces(textposition="inside", textinfo="percent+label")
            fig4.update_layout(
                height=340, showlegend=True,
                legend=dict(orientation="h", y=-0.15),
                margin=dict(l=20, r=20, t=20, b=40),
            )
            st.plotly_chart(fig4, use_container_width=True)

        # ── Salesperson performance ──
        st.markdown('<div class="section-title">🏆 Salesperson Performance</div>', unsafe_allow_html=True)
        sp_df = df.groupby("Salesperson").agg(
            Revenue=("Revenue", "sum"),
            Profit=("Profit", "sum"),
            Deals=("Units_Sold", "count"),
        ).reset_index().sort_values("Revenue", ascending=False)
        sp_df["Profit Margin %"] = (sp_df["Profit"] / sp_df["Revenue"] * 100).round(1)

        fig5 = px.scatter(
            sp_df, x="Revenue", y="Profit", size="Deals", color="Salesperson",
            text="Salesperson", size_max=50,
            color_discrete_sequence=px.colors.qualitative.Bold,
        )
        fig5.update_traces(textposition="top center", textfont_size=11)
        fig5.update_layout(
            height=350, showlegend=False,
            plot_bgcolor="white", paper_bgcolor="white",
            margin=dict(l=0, r=0, t=10, b=20),
            xaxis=dict(gridcolor="#f1f5f9", title="Total Revenue ($)"),
            yaxis=dict(gridcolor="#f1f5f9", title="Total Profit ($)"),
        )
        st.plotly_chart(fig5, use_container_width=True)

# ══════════════════════════════════════════════
#  TAB 3 — Raw Data
# ══════════════════════════════════════════════
with tab_data:
    if not st.session_state.index_built:
        st.info("Build the knowledge index first to view the data.")
    else:
        df = st.session_state.df.copy()

        st.markdown('<div class="section-title">🔎 Filter & Explore</div>', unsafe_allow_html=True)
        fc1, fc2, fc3 = st.columns(3)
        with fc1:
            regions = ["All"] + sorted(df["Region"].unique().tolist())
            sel_region = st.selectbox("Region", regions)
        with fc2:
            products = ["All"] + sorted(df["Product"].unique().tolist())
            sel_product = st.selectbox("Product", products)
        with fc3:
            salespeople = ["All"] + sorted(df["Salesperson"].unique().tolist())
            sel_sp = st.selectbox("Salesperson", salespeople)

        filtered = df.copy()
        if sel_region != "All":
            filtered = filtered[filtered["Region"] == sel_region]
        if sel_product != "All":
            filtered = filtered[filtered["Product"] == sel_product]
        if sel_sp != "All":
            filtered = filtered[filtered["Salesperson"] == sel_sp]

        st.markdown(f"**{len(filtered):,} records** | Revenue: **${filtered['Revenue'].sum():,.2f}** | Profit: **${filtered['Profit'].sum():,.2f}**")

        display_cols = ["Date", "Region", "Product", "Category", "Salesperson",
                        "Units_Sold", "Unit_Price", "Revenue", "Cost", "Profit", "Customer_Segment"]
        st.dataframe(
            filtered[display_cols].sort_values("Date", ascending=False).reset_index(drop=True),
            use_container_width=True,
            height=450,
        )

        csv_bytes = filtered.to_csv(index=False).encode()
        st.download_button(
            "⬇️ Download Filtered CSV",
            data=csv_bytes,
            file_name="filtered_sales.csv",
            mime="text/csv",
        )
