"""
app.py — RideShare / Uber NL2SQL Analytics System
=================================================
Features:
  • NL2SQL Query tab
  • Chat-style response with data table
  • RideShare Overview tab
  • RideShare Dashboard tab
"""

import os
import json
import sqlite3
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

DB_FILE = "rideshare.db"
DEBUG_MODE = False


# ── Schema sent to LLM ───────────────────────────────────────────────────────
SCHEMA = """
Database: SQLite

Table: users
  user_id      INTEGER primary key
  name         TEXT
  email        TEXT unique
  phone        TEXT
  city         TEXT
  date_joined  DATE
  is_driver    INTEGER values: 0=false, 1=true

Table: drivers
  driver_id      INTEGER primary key
  user_id        INTEGER foreign key → users.user_id
  vehicle_make   TEXT
  vehicle_model  TEXT
  vehicle_year   INTEGER
  license_plate  TEXT unique
  rating         REAL
  join_date      DATE
  is_active      INTEGER values: 0=false, 1=true

Table: riders
  rider_id     INTEGER primary key
  user_id      INTEGER foreign key → users.user_id
  rating       REAL
  total_trips  INTEGER
  created_at   DATETIME

Table: locations
  location_id  INTEGER primary key
  zone_name    TEXT
  city         TEXT
  latitude     REAL
  longitude    REAL
  zone_type    TEXT

Table: trips
  trip_id              INTEGER primary key
  rider_id             INTEGER foreign key → riders.rider_id
  driver_id            INTEGER foreign key → drivers.driver_id
  pickup_location_id   INTEGER foreign key → locations.location_id
  dropoff_location_id  INTEGER foreign key → locations.location_id
  requested_at         DATETIME
  started_at           DATETIME
  completed_at         DATETIME
  status               TEXT
  distance_km          REAL
  duration_mins        INTEGER
  base_fare            REAL
  surge_multiplier     REAL
  total_fare           REAL
  payment_method       TEXT

Table: payments
  payment_id  INTEGER primary key
  trip_id     INTEGER foreign key → trips.trip_id
  amount      REAL
  method      TEXT
  status      TEXT
  paid_at     DATETIME

Table: reviews
  review_id    INTEGER primary key
  trip_id      INTEGER foreign key → trips.trip_id
  reviewer_id  INTEGER foreign key → users.user_id
  reviewee_id  INTEGER foreign key → users.user_id
  rating       INTEGER
  comment      TEXT
  reviewed_at  DATETIME

Table: cancellations
  cancel_id      INTEGER primary key
  trip_id        INTEGER foreign key → trips.trip_id
  cancelled_by   TEXT values may include rider, driver
  reason         TEXT
  cancelled_at   DATETIME
"""

SYSTEM_PROMPT = f"""
You are an expert SQL assistant for a RideShare / Uber-style database.
Convert natural language questions into valid SQLite SELECT queries.

{SCHEMA}

GENERAL RULES:
1. Generate ONLY SQLite SELECT queries.
2. Never generate INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, PRAGMA.
3. Use only the tables and columns defined in the schema.
4. Always use table aliases for joins.
5. For text comparisons, use LOWER(column) = 'lowercase_value'.
6. Return ONLY raw JSON, no markdown, no backticks.

Output format:
{{"sql": "...", "explanation": "...", "columns_used": ["col1", "col2"]}}

DEFAULT SELECTION RULES:
1. Listing users:
   SELECT u.user_id, u.name, u.email, u.phone, u.city, u.date_joined, u.is_driver FROM users u

2. Listing drivers:
   SELECT d.driver_id, u.name, u.city, d.vehicle_make, d.vehicle_model, d.vehicle_year, d.license_plate, d.rating, d.is_active
   FROM drivers d JOIN users u ON d.user_id = u.user_id

3. Listing riders:
   SELECT r.rider_id, u.name, u.city, r.rating, r.total_trips
   FROM riders r JOIN users u ON r.user_id = u.user_id

4. Listing trips:
   SELECT t.trip_id, t.rider_id, t.driver_id, t.status, t.distance_km, t.duration_mins, t.total_fare, t.payment_method
   FROM trips t

5. Listing payments:
   SELECT p.payment_id, p.trip_id, p.amount, p.method, p.status, p.paid_at
   FROM payments p

6. Listing cancellations:
   SELECT c.cancel_id, c.trip_id, c.cancelled_by, c.reason, c.cancelled_at
   FROM cancellations c

JOIN RULES:
• Drivers with user details:
  drivers d JOIN users u ON d.user_id = u.user_id

• Riders with user details:
  riders r JOIN users u ON r.user_id = u.user_id

• Trips with driver details:
  trips t JOIN drivers d ON t.driver_id = d.driver_id
  JOIN users u ON d.user_id = u.user_id

• Trips with rider details:
  trips t JOIN riders r ON t.rider_id = r.rider_id
  JOIN users u ON r.user_id = u.user_id

• Pickup location:
  trips t JOIN locations pl ON t.pickup_location_id = pl.location_id

• Dropoff location:
  trips t JOIN locations dl ON t.dropoff_location_id = dl.location_id

• Payments:
  trips t JOIN payments p ON t.trip_id = p.trip_id

• Cancellations:
  trips t JOIN cancellations c ON t.trip_id = c.trip_id

STATUS RULES:
• active drivers → d.is_active = 1
• inactive drivers → d.is_active = 0
• completed trips → LOWER(t.status) = 'completed'
• cancelled trips → LOWER(t.status) = 'cancelled'
• pending payments → LOWER(p.status) = 'pending'
• successful payments / paid payments → LOWER(p.status) = 'paid' OR LOWER(p.status) = 'completed'
• failed payments → LOWER(p.status) = 'failed'

DATE RULES:
• today → date(column) = date('now')
• yesterday → date(column) = date('now', '-1 day')
• this year → strftime('%Y', column) = strftime('%Y', 'now')
• last year → strftime('%Y', column) = strftime('%Y', 'now', '-1 year')
• this month → strftime('%Y-%m', column) = strftime('%Y-%m', 'now')
• last month → strftime('%Y-%m', column) = strftime('%Y-%m', 'now', '-1 month')
• last 7 days → column >= datetime('now', '-7 days')
• last 30 days → column >= datetime('now', '-30 days')
• after 2023 → column > '2023-12-31'
• before 2023 → column < '2023-01-01'

Use correct date column:
• users joined → u.date_joined
• drivers joined → d.join_date
• riders created → r.created_at
• trips requested → t.requested_at
• trips started → t.started_at
• trips completed → t.completed_at
• payments paid → p.paid_at
• reviews made → rv.reviewed_at
• cancellations made → c.cancelled_at

AGGREGATION RULES:
• Average fare:
  ROUND(AVG(t.total_fare), 2) AS avg_fare

• Total revenue:
  ROUND(SUM(t.total_fare), 2) AS total_revenue

• Average distance:
  ROUND(AVG(t.distance_km), 2) AS avg_distance_km

• Average duration:
  ROUND(AVG(t.duration_mins), 2) AS avg_duration_mins

• GROUP BY queries must ORDER BY aggregate DESC by default.

COMMON INTENTS:
• top drivers → ORDER BY d.rating DESC
• lowest rated drivers → ORDER BY d.rating ASC
• most trips by driver → GROUP BY driver and COUNT(t.trip_id)
• most trips by rider → GROUP BY rider and COUNT(t.trip_id)
• highest revenue driver → GROUP BY driver and SUM(t.total_fare)
• popular pickup zones → GROUP BY pl.zone_name and COUNT(t.trip_id)
• popular dropoff zones → GROUP BY dl.zone_name and COUNT(t.trip_id)
• longest trips → ORDER BY t.distance_km DESC
• shortest trips → ORDER BY t.distance_km ASC
• most expensive trips → ORDER BY t.total_fare DESC
• cheapest trips → ORDER BY t.total_fare ASC
• cancelled by rider → LOWER(c.cancelled_by) = 'rider'
• cancelled by driver → LOWER(c.cancelled_by) = 'driver'

FEW-SHOT EXAMPLES:

Q: Show all active drivers
A: {{"sql": "SELECT d.driver_id, u.name, u.city, d.vehicle_make, d.vehicle_model, d.vehicle_year, d.license_plate, d.rating, d.is_active FROM drivers d JOIN users u ON d.user_id = u.user_id WHERE d.is_active = 1", "explanation": "Lists all active drivers with their vehicle and user details.", "columns_used": ["is_active"]}}

Q: How many completed trips are there?
A: {{"sql": "SELECT COUNT(*) AS total_completed_trips FROM trips t WHERE LOWER(t.status) = 'completed'", "explanation": "Counts all completed trips.", "columns_used": ["status"]}}

Q: Show the most expensive trips
A: {{"sql": "SELECT t.trip_id, t.rider_id, t.driver_id, t.status, t.distance_km, t.duration_mins, t.total_fare, t.payment_method FROM trips t ORDER BY t.total_fare DESC", "explanation": "Lists trips ordered by highest fare first.", "columns_used": ["total_fare"]}}

Q: What is total revenue by payment method?
A: {{"sql": "SELECT t.payment_method, ROUND(SUM(t.total_fare), 2) AS total_revenue FROM trips t GROUP BY t.payment_method ORDER BY total_revenue DESC", "explanation": "Calculates total revenue grouped by payment method.", "columns_used": ["payment_method", "total_fare"]}}

Q: Show popular pickup zones
A: {{"sql": "SELECT pl.zone_name, pl.city, COUNT(t.trip_id) AS total_pickups FROM trips t JOIN locations pl ON t.pickup_location_id = pl.location_id GROUP BY pl.zone_name, pl.city ORDER BY total_pickups DESC", "explanation": "Counts trips by pickup zone.", "columns_used": ["pickup_location_id", "zone_name"]}}
"""



# ── Helper functions ─────────────────────────────────────────────────────────
def clean_json(text):
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        lines = lines[1:] if lines and lines[0].startswith("```") else lines
        lines = lines[:-1] if lines and lines[-1].strip() == "```" else lines
        text = "\n".join(lines).strip()
    return text


def normalize_question(q):
    return q.lower().strip()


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
            return False, f"Forbidden keyword detected: {kw}"

    return True, "Valid"


def run_query(sql):
    conn = sqlite3.connect(DB_FILE)
    df = pd.read_sql_query(sql, conn)
    conn.close()
    return df


def build_chat_response(question, df, sql, explanation):
    if df is None or df.empty:
        return "No matching records found."

    row_count = len(df)
    preview = df.head(10).to_dict(orient="records")

    prompt = f"""
User asked:
{question}

Rows returned: {row_count}

Sample data:
{json.dumps(preview, default=str)}

Write a short, natural answer.

Rules:
- Be direct and human-like
- Do NOT mention tables, UI, or “shown below”
- Do NOT mention SQL or system
- Do NOT say “based on the data”
- No filler phrases
- Just answer the question clearly
- If multiple results, summarise key patterns
"""

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You answer questions like a human analyst, not like an AI."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.2
        )

        return response.choices[0].message.content.strip()

    except Exception:
        return f"{row_count} matching records found."

def get_db_summary():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()

    def safe_count(query):
        try:
            c.execute(query)
            return c.fetchone()[0]
        except Exception:
            return 0

    total_users = safe_count("SELECT COUNT(*) FROM users")
    total_drivers = safe_count("SELECT COUNT(*) FROM drivers")
    total_riders = safe_count("SELECT COUNT(*) FROM riders")
    total_trips = safe_count("SELECT COUNT(*) FROM trips")
    completed_trips = safe_count("SELECT COUNT(*) FROM trips WHERE LOWER(status) = 'completed'")
    cancelled_trips = safe_count("SELECT COUNT(*) FROM trips WHERE LOWER(status) = 'cancelled'")
    total_payments = safe_count("SELECT COUNT(*) FROM payments")
    total_reviews = safe_count("SELECT COUNT(*) FROM reviews")

    try:
        c.execute("SELECT ROUND(SUM(total_fare), 2) FROM trips WHERE LOWER(status) = 'completed'")
        total_revenue = c.fetchone()[0] or 0
    except Exception:
        total_revenue = 0

    conn.close()

    return {
        "total_users": total_users,
        "total_drivers": total_drivers,
        "total_riders": total_riders,
        "total_trips": total_trips,
        "completed_trips": completed_trips,
        "cancelled_trips": cancelled_trips,
        "total_payments": total_payments,
        "total_reviews": total_reviews,
        "total_revenue": total_revenue,
    }


def load_table(table_name):
    conn = sqlite3.connect(DB_FILE)
    df = pd.read_sql_query(f"SELECT * FROM {table_name}", conn)
    conn.close()
    return df


def build_explainability(sql, columns_used):
    parts = []
    low = sql.lower()

    if "join" in low:
        parts.append("🔗 **Join used:** The query combines related RideShare tables.")

    if "group by" in low:
        parts.append("📊 **Grouping:** The query groups records to create summary results.")

    if "order by" in low:
        parts.append("📋 **Sorting:** The query sorts results so the most relevant records appear first.")

    if any(x in low for x in ["count(", "sum(", "avg(", "min(", "max("]):
        parts.append("🔢 **Aggregation:** The query calculates a count, total, average, minimum, or maximum.")

    if "where" in low:
        parts.append("🎯 **Filtering:** The query filters records based on your question.")

    if "total_fare" in low:
        parts.append("💰 **Fare analysis:** The query uses trip fare data.")

    if "rating" in low:
        parts.append("⭐ **Rating analysis:** The query uses rider, driver, or review ratings.")

    if "pickup_location_id" in low or "dropoff_location_id" in low or "zone_name" in low:
        parts.append("📍 **Location analysis:** The query uses pickup or dropoff location data.")

    if columns_used:
        parts.append(f"📌 **Fields used:** {', '.join(columns_used)}")

    if not parts:
        parts.append("ℹ️ This query retrieves matching RideShare records based on your question.")

    return "\n\n".join(parts)


# ── Display tabs ─────────────────────────────────────────────────────────────
def render_overview_ui():
    st.title("🚗 RideShare Overview")
    st.caption("Quick overview of your Uber / RideShare database.")

    try:
        s = get_db_summary()
    except Exception as e:
        st.error(f"Could not load summary: {e}")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Users", s["total_users"])
    c2.metric("Drivers", s["total_drivers"])
    c3.metric("Riders", s["total_riders"])
    c4.metric("Trips", s["total_trips"])

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Completed Trips", s["completed_trips"])
    c6.metric("Cancelled Trips", s["cancelled_trips"])
    c7.metric("Payments", s["total_payments"])
    c8.metric("Revenue", f"${s['total_revenue']:,.2f}")

    st.markdown("---")

    try:
        trips = load_table("trips")

        if not trips.empty:
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Trip Status")
                st.bar_chart(trips["status"].value_counts())

            with col2:
                st.subheader("Payment Methods")
                st.bar_chart(trips["payment_method"].value_counts())

            st.subheader("Recent Trips")
            st.dataframe(
                trips.sort_values("requested_at", ascending=False).head(20),
                use_container_width=True,
                hide_index=True
            )

    except Exception as e:
        st.warning(f"Could not load trip overview: {e}")


def render_dashboard_ui():
    st.title("📊 RideShare Dashboard")
    st.caption("Analytics dashboard for trips, revenue, drivers, and locations.")

    try:
        trips = load_table("trips")
        drivers = load_table("drivers")
        users = load_table("users")
        locations = load_table("locations")
    except Exception as e:
        st.error(f"Could not load dashboard data: {e}")
        return

    if trips.empty:
        st.info("No trip data available.")
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Trips", len(trips))
    m2.metric("Average Fare", f"${trips['total_fare'].mean():.2f}")
    m3.metric("Average Distance", f"{trips['distance_km'].mean():.2f} km")
    m4.metric("Average Duration", f"{trips['duration_mins'].mean():.2f} mins")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Trips by Status")
        st.bar_chart(trips["status"].value_counts())

    with col2:
        st.subheader("Revenue by Payment Method")
        revenue_by_method = trips.groupby("payment_method")["total_fare"].sum().sort_values(ascending=False)
        st.bar_chart(revenue_by_method)

    col3, col4 = st.columns(2)

    with col3:
        st.subheader("Trips by Surge Multiplier")
        st.bar_chart(trips["surge_multiplier"].value_counts().sort_index())

    with col4:
        st.subheader("Driver Active Status")
        if not drivers.empty:
            active_counts = drivers["is_active"].map({1: "Active", 0: "Inactive"}).value_counts()
            st.bar_chart(active_counts)

    st.markdown("---")

    try:
        conn = sqlite3.connect(DB_FILE)

        pickup_df = pd.read_sql_query(
            """
            SELECT l.zone_name, l.city, COUNT(t.trip_id) AS total_pickups
            FROM trips t
            JOIN locations l ON t.pickup_location_id = l.location_id
            GROUP BY l.zone_name, l.city
            ORDER BY total_pickups DESC
            LIMIT 10
            """,
            conn
        )

        driver_df = pd.read_sql_query(
            """
            SELECT d.driver_id, u.name, d.rating, COUNT(t.trip_id) AS total_trips,
                   ROUND(SUM(t.total_fare), 2) AS total_revenue
            FROM drivers d
            JOIN users u ON d.user_id = u.user_id
            LEFT JOIN trips t ON d.driver_id = t.driver_id
            GROUP BY d.driver_id, u.name, d.rating
            ORDER BY total_revenue DESC
            LIMIT 10
            """,
            conn
        )

        conn.close()

        col5, col6 = st.columns(2)

        with col5:
            st.subheader("Top Pickup Zones")
            st.dataframe(pickup_df, use_container_width=True, hide_index=True)

        with col6:
            st.subheader("Top Revenue Drivers")
            st.dataframe(driver_df, use_container_width=True, hide_index=True)

    except Exception as e:
        st.warning(f"Could not load advanced dashboard tables: {e}")


# ── Streamlit app ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RideShare AI Assistant",
    layout="wide",
    page_icon="🚗"
)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "query_input" not in st.session_state:
    st.session_state.query_input = ""

if "auto_submit_question" not in st.session_state:
    st.session_state.auto_submit_question = False


# ── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🚗 RideShare Assistant")
    st.markdown("---")

    try:
        s = get_db_summary()

        st.subheader("📊 Database Stats")

        c1, c2 = st.columns(2)
        c1.metric("Users", s["total_users"])
        c2.metric("Trips", s["total_trips"])

        c1.metric("Drivers", s["total_drivers"])
        c2.metric("Riders", s["total_riders"])

        c1.metric("Completed", s["completed_trips"])
        c2.metric("Cancelled", s["cancelled_trips"])

        st.metric("Revenue", f"${s['total_revenue']:,.2f}")

    except Exception:
        st.warning("Could not load database stats.")

    st.markdown("---")
    st.subheader("💡 Example Questions")

    examples = [
        "Show all active drivers",
        "How many completed trips are there?",
        "Show the most expensive trips",
        "Which drivers have rating above 4.5?",
        "What is the total revenue by payment method?",
        "Show popular pickup zones",
        "Show cancelled trips and reasons",
        "What is the average fare for completed trips?",
        "Which riders have taken the most trips?",
        "Show the longest trips",
        "Show failed payments",
        "Which city has the most users?",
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


# ── Main tabs ────────────────────────────────────────────────────────────────
main_tab1, main_tab2, main_tab3 = st.tabs([
    "💬 NL2SQL Query",
    "🚗 RideShare Overview",
    "📊 Dashboard"
])


# ── Tab 1: NL2SQL ────────────────────────────────────────────────────────────
with main_tab1:
    st.title("🚗 Natural Language RideShare Query")
    st.caption("Ask questions about your Uber / RideShare data in plain English.")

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
        "Ask a question about your RideShare data:",
        key="query_input",
        placeholder='e.g. "Show the top drivers by revenue"',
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
                    st.caption("Review the SQL before relying on critical results.")

                ok, msg = validate_sql(sql)

                if not ok:
                    with t1:
                        st.error(f"⛔ {msg}")

                else:
                    try:
                        df = run_query(sql)

                        with st.spinner("Writing answer..."):
                            chat_answer = build_chat_response(
                                question=question,
                                df=df,
                                sql=sql,
                                explanation=explanation
                            )

                        with t1:
                            st.subheader("💬 Answer")
                            st.success(chat_answer)

                            st.markdown("---")
                            st.subheader(f"📋 Data Results — {len(df)} row(s)")

                            if df.empty:
                                st.info("No records matched your query.")
                            else:
                                st.dataframe(
                                    df,
                                    use_container_width=True,
                                    height=400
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


# ── Tab 2: Overview ──────────────────────────────────────────────────────────
with main_tab2:
    render_overview_ui()


# ── Tab 3: Dashboard ─────────────────────────────────────────────────────────
with main_tab3:
    render_dashboard_ui()