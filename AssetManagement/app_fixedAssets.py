"""
app.py — Enhanced Fixed Asset Management NL2SQL System
=======================================================
Features:
  • NL2SQL Query tab
  • Clean chat-style answer with data output
  • ML Risk Prediction tab — display-only UI/data
  • Risk Dashboard tab — display-only UI/data
"""

import os
import json
import sqlite3
import pandas as pd
import streamlit as st
from datetime import datetime
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

DB_FILE = "assets.db"
DEBUG_MODE = False


SCHEMA = """
Database: SQLite

Table: assets
  asset_id          INTEGER  primary key
  asset_name        TEXT
  category          TEXT     values: Laptop, Printer, Projector, Server, Network, HVAC, Vehicle, Furniture, Monitor, Phone
  purchase_date     TEXT     format YYYY-MM-DD
  purchase_cost     REAL
  location          TEXT
  condition         TEXT     values: Good, Fair, Poor
  warranty_expiry   TEXT     format YYYY-MM-DD
  status            TEXT     values: Active, Needs Repair, Decommissioned, Under Maintenance
  depreciation_rate REAL
  current_value     REAL
  last_maintenance  TEXT     YYYY-MM-DD or NULL
  risk_level        TEXT     values: High, Medium, Low

Table: maintenance
  maintenance_id   INTEGER  primary key
  asset_id         INTEGER  foreign key → assets.asset_id
  maintenance_date TEXT
  maintenance_type TEXT
  cost             REAL
  technician       TEXT
  notes            TEXT
"""

SYSTEM_PROMPT = f"""
You are an expert SQL assistant for a Fixed Asset Management system.
Convert natural language questions into valid SQLite SELECT queries.

{SCHEMA}

GENERAL RULES:
1. Generate ONLY SQLite SELECT queries.
2. Never generate INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, or PRAGMA.
3. Use only the tables and columns defined in the schema.
4. Return ONLY raw JSON. No markdown. No backticks.

Output format:
{{"sql": "...", "explanation": "...", "columns_used": ["col1", "col2"]}}

COLUMN SELECTION RULES:
1. Default listing/filtering query:
   SELECT asset_id, asset_name, category, location, condition, status

2. Add extra columns when relevant:
   • purchase questions → purchase_date, purchase_cost
   • warranty questions → warranty_expiry
   • risk questions → risk_level
   • maintenance questions → last_maintenance
   • value questions → current_value

3. Count queries:
   SELECT COUNT(*) AS total_<thing>

4. Most expensive / cheapest:
   SELECT asset_id, asset_name, category, purchase_cost

5. Join with maintenance:
   Use aliases:
   assets a
   maintenance m

DATE RULES:
• after 2022 → purchase_date > '2022-12-31'
• before 2020 → purchase_date < '2020-01-01'
• after 2020 → purchase_date > '2020-12-31'
• in the last year → date('now', '-365 days')
• more than 4 years ago → date('now', '-4 years')
• expired warranty → warranty_expiry < date('now')
• under warranty → warranty_expiry >= date('now')

MAINTENANCE RULES:
• no maintenance record / never maintained → last_maintenance IS NULL
• not had maintenance in the last year → last_maintenance < date('now','-365 days') OR last_maintenance IS NULL
• total maintenance cost per asset → LEFT JOIN maintenance
• count maintenance events per asset → LEFT JOIN + COUNT(m.maintenance_id)

VALUE MAPPINGS:
• bad / damaged / broken condition → Poor
• average / okay condition → Fair
• excellent condition → Good
• broken / not working status → Needs Repair
• Use LOWER(column) = 'lowercase_value' for text comparisons.

AGGREGATION RULES:
• ROUND money averages to 2 decimals.
• GROUP BY queries must ORDER BY aggregate DESC.
• below 30 percent of purchase cost → current_value < purchase_cost * 0.30
• percentage column → ROUND(current_value * 100.0 / purchase_cost, 1) AS value_pct

FEW-SHOT EXAMPLES:

Q: Show me all the laptops we have
A: {{"sql": "SELECT asset_id, asset_name, category, location, condition, status FROM assets WHERE LOWER(category) = 'laptop'", "explanation": "Lists all laptop assets with their location and status.", "columns_used": ["category"]}}

Q: How many servers do we have in total?
A: {{"sql": "SELECT COUNT(*) AS total_servers FROM assets WHERE LOWER(category) = 'server'", "explanation": "Counts the total number of server assets.", "columns_used": ["category"]}}

Q: Which assets were purchased after 2021?
A: {{"sql": "SELECT asset_id, asset_name, category, purchase_date, purchase_cost FROM assets WHERE purchase_date > '2021-12-31'", "explanation": "Lists assets bought after 2021.", "columns_used": ["purchase_date"]}}

Q: Which assets have no maintenance record?
A: {{"sql": "SELECT asset_id, asset_name, category, location, condition, status, last_maintenance FROM assets WHERE last_maintenance IS NULL", "explanation": "Lists assets that have no last maintenance date.", "columns_used": ["last_maintenance"]}}

Q: What is the total maintenance cost for each asset?
A: {{"sql": "SELECT a.asset_id, a.asset_name, a.category, ROUND(COALESCE(SUM(m.cost), 0), 2) AS total_maint_cost FROM assets a LEFT JOIN maintenance m ON a.asset_id = m.asset_id GROUP BY a.asset_id, a.asset_name, a.category ORDER BY total_maint_cost DESC", "explanation": "Calculates total maintenance cost for each asset.", "columns_used": ["cost"]}}
"""


def clean_json(text):
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        lines = lines[1:] if lines and lines[0].startswith("```") else lines
        lines = lines[:-1] if lines and lines[-1].strip() == "```" else lines
        text = "\n".join(lines).strip()
    return text


def normalize_question(q):
    q = q.lower()
    for old, new in {
        "bad condition": "poor condition",
        "bad": "poor",
        "damaged": "poor",
        "broken": "poor",
        "average condition": "fair condition",
        "okay condition": "fair condition",
        "excellent condition": "good condition",
    }.items():
        q = q.replace(old, new)
    return q


def generate_sql(question):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    for turn in st.session_state.get("chat_history", [])[-6:]:
        messages.append({"role": "user", "content": turn["question"]})
        messages.append({
            "role": "assistant",
            "content": json.dumps({
                "sql": turn["sql"],
                "explanation": turn["explanation"],
                "columns_used": []
            })
        })

    messages.append({"role": "user", "content": normalize_question(question)})

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        temperature=0
    )

    raw = response.choices[0].message.content.strip()
    cleaned = clean_json(raw)

    try:
        data = json.loads(cleaned)
        return (
            data.get("sql", "").strip(),
            data.get("explanation", "").strip(),
            data.get("columns_used", []),
            raw
        )
    except json.JSONDecodeError as e:
        return None, None, [], f"JSON error: {e}\n\nRaw:\n{raw}"


FORBIDDEN = [
    "insert", "update", "delete", "drop", "alter", "create",
    "pragma", "attach", "detach", "replace", "truncate"
]


def validate_sql(sql):
    if not sql:
        return False, "No SQL generated."

    low = sql.strip().lower()

    if not low.startswith("select"):
        return False, "Only SELECT queries allowed."

    for kw in FORBIDDEN:
        if kw in low:
            return False, f"Forbidden keyword: {kw}"

    return True, "Valid"


def run_query(sql):
    conn = sqlite3.connect(DB_FILE)
    df = pd.read_sql_query(sql, conn)
    conn.close()
    return df


def build_chat_response(question, df):
    if df is None or df.empty:
        return "No matching records found."

    row_count = len(df)
    preview = df.head(10).to_dict(orient="records")

    prompt = f"""
User question:
{question}

Rows returned:
{row_count}

Sample records:
{json.dumps(preview, default=str)}

Write a short natural answer.

Rules:
- Do not mention SQL.
- Do not mention JSON.
- Do not mention database internals.
- Do not mention tables, UI, screen, below, above, or shown.
- Do not say "based on the data".
- Do not say "if you'd like".
- Answer directly.
- Keep it concise.
"""

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": "You answer like a concise business analyst. No AI-style filler."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.2
        )

        return response.choices[0].message.content.strip()

    except Exception:
        return f"{row_count} matching record(s) found."


def get_db_summary():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()

    c.execute("SELECT COUNT(*) FROM assets")
    total = c.fetchone()[0]

    c.execute("SELECT COUNT(*) FROM assets WHERE status='Active'")
    active = c.fetchone()[0]

    c.execute("SELECT COUNT(*) FROM assets WHERE risk_level='High'")
    high = c.fetchone()[0]

    c.execute("SELECT COUNT(*) FROM assets WHERE warranty_expiry < date('now')")
    expired = c.fetchone()[0]

    c.execute("SELECT COUNT(*) FROM maintenance")
    maint = c.fetchone()[0]

    c.execute("SELECT COUNT(*) FROM assets WHERE condition='Poor'")
    poor = c.fetchone()[0]

    conn.close()

    return {
        "total": total,
        "active": active,
        "high_risk": high,
        "warranty_expired": expired,
        "maintenance_records": maint,
        "poor": poor
    }


def load_assets_data():
    conn = sqlite3.connect(DB_FILE)
    df = pd.read_sql_query("SELECT * FROM assets", conn)
    conn.close()
    return df


def load_maintenance_summary():
    conn = sqlite3.connect(DB_FILE)
    df = pd.read_sql_query(
        """
        SELECT a.category, a.risk_level, m.cost, m.maintenance_date
        FROM maintenance m
        JOIN assets a ON a.asset_id = m.asset_id
        """,
        conn,
    )
    conn.close()
    return df


def render_ml_risk_prediction_ui():
    st.title("🤖 ML Risk Prediction")
    st.caption("Unstructured asset risk overview.")

    try:
        assets_df = load_assets_data()
    except Exception as e:
        st.error(f"Could not load asset data: {e}")
        return

    if assets_df.empty:
        st.info("No asset data available.")
        return

    high_count = len(assets_df[assets_df["risk_level"] == "High"])
    medium_count = len(assets_df[assets_df["risk_level"] == "Medium"])
    low_count = len(assets_df[assets_df["risk_level"] == "Low"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Assets", len(assets_df))
    c2.metric("🔴 High Risk", high_count)
    c3.metric("🟡 Medium Risk", medium_count)
    c4.metric("🟢 Low Risk", low_count)

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Risk Level Summary")
        st.bar_chart(assets_df["risk_level"].value_counts())

    with col2:
        st.subheader("Risk by Condition")
        risk_condition = assets_df.groupby(["condition", "risk_level"]).size().unstack(fill_value=0)
        st.bar_chart(risk_condition)

    st.markdown("---")
    st.subheader("Asset Risk Data")

    display_cols = [
        "asset_id", "asset_name", "category", "location", "condition",
        "status", "warranty_expiry", "last_maintenance", "risk_level",
    ]

    existing_cols = [c for c in display_cols if c in assets_df.columns]

    st.dataframe(
        assets_df[existing_cols].sort_values(["risk_level", "asset_name"]),
        use_container_width=True,
        hide_index=True,
        height=450,
    )


def render_risk_dashboard_ui():
    st.title("📊 Risk Dashboard")
    st.caption("Asset risk dashboard.")

    try:
        all_assets = load_assets_data()
        all_maint = load_maintenance_summary()
    except Exception as e:
        st.error(f"Could not load dashboard data: {e}")
        return

    if all_assets.empty:
        st.info("No asset data available.")
        return

    today = datetime.now().strftime("%Y-%m-%d")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Assets", len(all_assets))
    m2.metric("🔴 High Risk", len(all_assets[all_assets.risk_level == "High"]))
    m3.metric("🟡 Medium Risk", len(all_assets[all_assets.risk_level == "Medium"]))
    m4.metric("⚠️ Warranty Expired", len(all_assets[all_assets.warranty_expiry < today]))
    m5.metric("🔧 Need Repair", len(all_assets[all_assets.status == "Needs Repair"]))

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Assets by Risk Level")
        st.bar_chart(all_assets["risk_level"].value_counts())

    with col2:
        st.subheader("Assets by Category")
        st.bar_chart(all_assets["category"].value_counts())

    col3, col4 = st.columns(2)

    with col3:
        st.subheader("Assets by Condition")
        st.bar_chart(all_assets["condition"].value_counts())

    with col4:
        st.subheader("Assets by Status")
        st.bar_chart(all_assets["status"].value_counts())

    st.markdown("---")

    st.subheader("Risk Level Distribution by Category")
    risk_cat = all_assets.groupby(["category", "risk_level"]).size().unstack(fill_value=0)
    st.bar_chart(risk_cat)

    st.markdown("---")
    st.subheader("🔴 High Risk Assets")

    top_risk_cols = [
        "asset_name", "category", "location", "condition",
        "warranty_expiry", "last_maintenance", "current_value", "status",
    ]

    existing_top_cols = [c for c in top_risk_cols if c in all_assets.columns]
    high_risk_df = all_assets[all_assets.risk_level == "High"][existing_top_cols]

    st.dataframe(
        high_risk_df,
        use_container_width=True,
        hide_index=True,
        height=300
    )

    if not all_maint.empty:
        st.markdown("---")
        st.subheader("💰 Total Maintenance Cost by Category")

        maint_cost = all_maint.groupby("category")["cost"].sum().sort_values(ascending=False)
        st.bar_chart(maint_cost)


def build_explainability(sql, columns_used):
    parts = []
    low = sql.lower()

    if "risk_level" in low:
        parts.append("🔍 **Risk Assessment:** Filters assets by risk level.")

    if "warranty_expiry" in low and "date(" in low:
        parts.append("🛡️ **Warranty Check:** Compares warranty expiry dates with today's date.")

    if "last_maintenance" in low:
        parts.append("🔧 **Maintenance Filter:** Uses last maintenance date to identify maintenance-related assets.")

    if "join" in low:
        parts.append("🔗 **Table Join:** Combines asset details with maintenance records.")

    if "group by" in low:
        parts.append("📊 **Grouping:** Groups records to calculate totals or summaries.")

    if "order by" in low:
        parts.append("📋 **Sorting:** Orders the results by the most relevant value.")

    if any(a in low for a in ["count(", "sum(", "avg(", "min(", "max("]):
        parts.append("🔢 **Aggregation:** Calculates a summary value such as count, total, average, minimum, or maximum.")

    if columns_used:
        parts.append(f"📌 **Fields used:** {', '.join(columns_used)}")

    if not parts:
        parts.append("ℹ️ Retrieves matching asset records using your question criteria.")

    return "\n\n".join(parts)


@st.cache_resource
def load_ml_model():
    try:
        from ml_model import load_model
        return load_model()
    except Exception as e:
        return None, str(e)


st.set_page_config(
    page_title="Fixed Asset AI Assistant",
    layout="wide",
    page_icon="🏭"
)


if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "query_input" not in st.session_state:
    st.session_state.query_input = ""

if "auto_submit_question" not in st.session_state:
    st.session_state.auto_submit_question = False


with st.sidebar:
    st.title("🏭 Asset Assistant")
    st.markdown("---")

    try:
        s = get_db_summary()

        st.subheader("📊 Live Database Stats")

        c1, c2 = st.columns(2)

        c1.metric("Total Assets", s["total"])
        c2.metric("Active", s["active"])

        c1.metric("🔴 High Risk", s["high_risk"], delta_color="inverse")
        c2.metric("⚠️ Poor Condition", s["poor"], delta_color="inverse")

        c1.metric("Warranty Expired", s["warranty_expired"], delta_color="inverse")
        c2.metric("Maint. Records", s["maintenance_records"])

    except Exception:
        st.warning("Could not load DB stats.")

    st.markdown("---")
    st.subheader("💡 Example Questions")

    examples = [
        "Show all high risk laptops",
        "Which assets have expired warranties?",
        "List servers in poor condition",
        "Show maintenance history for HVAC units",
        "How many active assets per category?",
        "Which assets have not had maintenance in the last year?",
        "What is the average current value of laptops?",
        "Show all assets in the Server Room",
        "Which vehicles need repair?",
        "List the 5 most expensive assets",
        "Show assets purchased after 2022",
        "Which assets are under warranty and in good condition?",
    ]

    for ex in examples:
        if st.button(ex, key=f"example_{ex}", use_container_width=True):
            st.session_state.query_input = ex
            st.session_state.auto_submit_question = True
            st.rerun()

    st.markdown("---")

    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()


main_tab1, main_tab2, main_tab3 = st.tabs([
    "💬 NL2SQL Query",
    "🤖 ML Risk Prediction",
    "📊 Risk Dashboard"
])


with main_tab1:
    st.title("🏭 Natural Language Asset Query")
    st.caption("Ask questions about your assets in plain English.")

    if st.session_state.chat_history:
        st.subheader("💬 Conversation History")

        for turn in st.session_state.chat_history:
            with st.chat_message("user"):
                st.write(turn["question"])

            with st.chat_message("assistant"):
                if turn.get("chat_answer"):
                    st.write(turn["chat_answer"])

                st.code(turn["sql"], language="sql")
                st.write(turn["explanation"])

                if turn.get("row_count") is not None:
                    st.caption(f"↳ {turn['row_count']} row(s) returned")

        st.markdown("---")

    question = st.text_input(
        "Ask a question about your assets:",
        key="query_input",
        placeholder='e.g. "Show all high risk assets with expired warranties"',
    )

    ask_clicked = st.button("🔍 Ask", type="primary")
    should_run_query = ask_clicked or st.session_state.auto_submit_question

    if should_run_query:
        st.session_state.auto_submit_question = False

        if not question.strip():
            st.warning("Please enter a question.")

        else:
            with st.spinner("Generating SQL..."):
                sql, explanation, columns_used, raw = generate_sql(question)

            if not sql:
                st.error("The model did not return a valid response.")
                st.code(raw)

            else:
                t1, t2, t3 = st.tabs([
                    "💬 Answer & Results",
                    "🔍 SQL",
                    "💡 Explainability"
                ])

                with t2:
                    st.subheader("Generated SQL")
                    st.code(sql, language="sql")
                    st.info(f"**What this does:** {explanation}")

                with t3:
                    st.subheader("Why was this query generated?")
                    st.markdown(build_explainability(sql, columns_used))
                    st.caption("Review the SQL before relying on results for critical decisions.")

                ok, msg = validate_sql(sql)

                if not ok:
                    with t1:
                        st.error(f"⛔ {msg}")

                else:
                    try:
                        df = run_query(sql)
                        chat_answer = build_chat_response(question, df)

                        with t1:
                            st.subheader("💬 Answer")
                            st.success(chat_answer)

                            st.markdown("---")
                            st.subheader(f"📋 Results — {len(df)} row(s)")

                            if df.empty:
                                st.info("No records matched your query.")

                            else:
                                st.dataframe(
                                    df,
                                    use_container_width=True,
                                    height=400
                                )

                                if "risk_level" in df.columns:
                                    vc = df["risk_level"].value_counts()
                                    cols = st.columns(len(vc))

                                    icons = {
                                        "High": "🔴",
                                        "Medium": "🟡",
                                        "Low": "🟢"
                                    }

                                    for i, (r, c) in enumerate(vc.items()):
                                        cols[i].metric(
                                            f"{icons.get(r, '⚪')} {r} Risk",
                                            c
                                        )

                                st.download_button(
                                    "⬇️ Download CSV",
                                    df.to_csv(index=False).encode(),
                                    "results.csv",
                                    "text/csv"
                                )

                        st.session_state.chat_history.append({
                            "question": question,
                            "sql": sql,
                            "explanation": explanation,
                            "row_count": len(df),
                            "chat_answer": chat_answer
                        })

                    except Exception as e:
                        with t1:
                            st.error(f"SQL error: {e}")

                if DEBUG_MODE:
                    with st.expander("Debug"):
                        st.code(raw)
                        st.write("Columns used:", columns_used)
                        st.write("Validation:", msg)


with main_tab2:
    render_ml_risk_prediction_ui()


with main_tab3:
    render_risk_dashboard_ui()