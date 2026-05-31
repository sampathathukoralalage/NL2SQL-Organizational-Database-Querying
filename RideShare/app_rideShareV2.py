"""
app2.py — RideShare / Uber NL2SQL Analytics System (IMPROVED)
=============================================================
Features:
  • Self-correction module (like DIN-SQL Stage 4)
  • Query classification (Easy/Medium/Complex)
  • Enhanced few-shot examples
  • Two-stage LLM pipeline
"""

import os
import json
import re
import sqlite3
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

DB_FILE = "rideshare.db"
DEBUG_MODE = False

# ============================================================================
# SCHEMA DEFINITION
# ============================================================================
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

# ============================================================================
# ENHANCED SYSTEM PROMPT (More examples, clearer rules)
# ============================================================================
SYSTEM_PROMPT = f"""
You are an expert SQL assistant for a RideShare / Uber-style database.
Convert natural language questions into valid SQLite SELECT queries.

{SCHEMA}

CRITICAL RULES - FOLLOW THESE EXACTLY:
1. Generate ONLY SQLite SELECT queries. NEVER use INSERT, UPDATE, DELETE.
2. For text comparisons, ALWAYS use LOWER(column) = 'lowercase_value'
3. For LEFT JOIN (when you want all records from left table even if no match in right):
   Use LEFT JOIN, not INNER JOIN
4. For dates:
   - "today" → date('now')
   - "yesterday" → date('now', '-1 day')
   - "last 7 days" → column >= datetime('now', '-7 days')
   - "last year" → strftime('%Y', column) = strftime('%Y', 'now', '-1 year')
   - "expired" → expiration_date < date('now')
   - NEVER use hardcoded dates like '2022-10-01'
5. For money calculations, ALWAYS use ROUND(SUM(amount), 2)
6. For COUNT queries, ONLY return the count, no extra columns
7. Return ONLY raw JSON, no markdown, no backticks

Output format:
{{"sql": "...", "explanation": "...", "columns_used": ["col1", "col2"]}}

DEFAULT SELECTION RULES:
• Listing users: SELECT u.user_id, u.name, u.email, u.phone, u.city, u.date_joined, u.is_driver FROM users u
• Listing drivers: SELECT d.driver_id, u.name, u.city, d.vehicle_make, d.vehicle_model, d.vehicle_year, d.license_plate, d.rating, d.is_active FROM drivers d JOIN users u ON d.user_id = u.user_id
• Listing trips: SELECT t.trip_id, t.rider_id, t.driver_id, t.status, t.distance_km, t.duration_mins, t.total_fare, t.payment_method FROM trips t

JOIN PATTERNS (USE THESE EXACTLY):
• Drivers + Users: drivers d JOIN users u ON d.user_id = u.user_id
• Trips + Drivers + Users: trips t JOIN drivers d ON t.driver_id = d.driver_id JOIN users u ON d.user_id = u.user_id
• Trips + Riders + Users: trips t JOIN riders r ON t.rider_id = r.rider_id JOIN users u ON r.user_id = u.user_id
• Trips + Pickup Location: trips t JOIN locations pl ON t.pickup_location_id = pl.location_id
• Trips + Payments: trips t JOIN payments p ON t.trip_id = p.trip_id
• Trips + Cancellations: trips t JOIN cancellations c ON t.trip_id = c.trip_id

VALUE MAPPINGS (USE THESE):
• "active" drivers → d.is_active = 1
• "completed" trips → LOWER(t.status) = 'completed'
• "cancelled" trips → LOWER(t.status) = 'cancelled'
• "failed" payments → LOWER(p.status) = 'failed'

FEW-SHOT EXAMPLES:

Q: Show all active drivers
A: {{"sql": "SELECT d.driver_id, u.name, u.city, d.vehicle_make, d.vehicle_model, d.vehicle_year, d.license_plate, d.rating, d.is_active FROM drivers d JOIN users u ON d.user_id = u.user_id WHERE d.is_active = 1", "explanation": "Lists all active drivers with their vehicle and user details.", "columns_used": ["is_active"]}}

Q: How many completed trips are there?
A: {{"sql": "SELECT COUNT(*) AS total_completed_trips FROM trips t WHERE LOWER(t.status) = 'completed'", "explanation": "Counts all completed trips.", "columns_used": ["status"]}}

Q: Show the most expensive trips
A: {{"sql": "SELECT t.trip_id, t.rider_id, t.driver_id, t.status, t.distance_km, t.duration_mins, t.total_fare, t.payment_method FROM trips t ORDER BY t.total_fare DESC LIMIT 10", "explanation": "Lists trips ordered by highest fare first.", "columns_used": ["total_fare"]}}

Q: What is total revenue by payment method?
A: {{"sql": "SELECT t.payment_method, ROUND(SUM(t.total_fare), 2) AS total_revenue FROM trips t WHERE LOWER(t.status) = 'completed' GROUP BY t.payment_method ORDER BY total_revenue DESC", "explanation": "Calculates total revenue grouped by payment method.", "columns_used": ["payment_method", "total_fare"]}}

Q: Show popular pickup zones
A: {{"sql": "SELECT pl.zone_name, pl.city, COUNT(t.trip_id) AS total_pickups FROM trips t JOIN locations pl ON t.pickup_location_id = pl.location_id GROUP BY pl.zone_name, pl.city ORDER BY total_pickups DESC", "explanation": "Counts trips by pickup zone.", "columns_used": ["pickup_location_id", "zone_name"]}}

Q: Show drivers with no trips
A: {{"sql": "SELECT d.driver_id, u.name FROM drivers d JOIN users u ON d.user_id = u.user_id LEFT JOIN trips t ON d.driver_id = t.driver_id WHERE t.trip_id IS NULL", "explanation": "Finds drivers who have never completed a trip using LEFT JOIN to check for NULL trip_id.", "columns_used": ["driver_id", "trip_id"]}}

Q: What is the average fare per city?
A: {{"sql": "SELECT u.city, ROUND(AVG(t.total_fare), 2) AS avg_fare, COUNT(t.trip_id) AS total_trips FROM trips t JOIN riders r ON t.rider_id = r.rider_id JOIN users u ON r.user_id = u.user_id WHERE LOWER(t.status) = 'completed' GROUP BY u.city ORDER BY avg_fare DESC", "explanation": "Calculates average fare per city for completed trips.", "columns_used": ["city", "total_fare"]}}

Q: Show failed payments
A: {{"sql": "SELECT p.payment_id, p.trip_id, p.amount, p.method, p.status FROM payments p WHERE LOWER(p.status) = 'failed'", "explanation": "Lists all failed payments.", "columns_used": ["status"]}}

Q: Which drivers have the highest revenue?
A: {{"sql": "SELECT u.name, d.rating, COUNT(t.trip_id) AS total_trips, ROUND(SUM(t.total_fare), 2) AS total_revenue FROM drivers d JOIN users u ON d.user_id = u.user_id LEFT JOIN trips t ON d.driver_id = t.driver_id AND LOWER(t.status) = 'completed' GROUP BY d.driver_id, u.name, d.rating ORDER BY total_revenue DESC LIMIT 10", "explanation": "Lists drivers by total revenue from completed trips. Uses LEFT JOIN to include drivers with zero trips.", "columns_used": ["driver_id", "total_fare"]}}
"""

# ============================================================================
# QUERY CLASSIFICATION FUNCTION (NEW - Like DIN-SQL Stage 2)
# ============================================================================

def classify_query(question):
    """Classify query as Easy, Medium, or Complex"""
    
    classification_prompt = f"""
Classify this question into ONE category:
- EASY: Single table, no JOIN, simple WHERE condition
- MEDIUM: Needs JOIN (2+ tables) but no subqueries
- COMPLEX: Needs JOIN + subqueries OR UNION OR HAVING OR complex date logic

Question: "{question}"

Return ONLY: EASY, MEDIUM, or COMPLEX
"""
    
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": classification_prompt}],
            temperature=0
        )
        classification = response.choices[0].message.content.strip().upper()
        if "EASY" in classification:
            return "EASY"
        elif "MEDIUM" in classification:
            return "MEDIUM"
        else:
            return "COMPLEX"
    except:
        return "MEDIUM"  # Default

# ============================================================================
# SELF-CORRECTION FUNCTION (NEW - Like DIN-SQL Stage 4)
# ============================================================================

def self_correct_sql(sql, question):
    """Fix common SQL errors - improves accuracy by 2-5%"""
    
    # Skip correction if SQL is too short or clearly empty
    if not sql or len(sql) < 10:
        return sql
    
    correction_prompt = f"""
You are an expert SQL assistant. Fix any errors in this SQL query.

Original question: {question}

Database schema includes tables: users, drivers, riders, locations, trips, payments, reviews, cancellations

Buggy SQL:
{sql}

Fix these issues if present:
1. Wrong column names (use only columns from schema)
2. Wrong join type (use LEFT JOIN instead of INNER JOIN when you need all records)
3. Missing ROUND() on AVG or SUM for money values
4. Hardcoded dates (use date('now') or datetime('now', '-X days'))
5. Missing LOWER() for text comparisons
6. Wrong table names
7. Missing LIMIT when needed
8. Extra or missing DISTINCT

Return ONLY the corrected SQL query. No explanation. No markdown.
"""
    
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": correction_prompt}],
            temperature=0
        )
        corrected = response.choices[0].message.content.strip()
        
        # Remove markdown if present
        corrected = re.sub(r'^```sql\n?', '', corrected)
        corrected = re.sub(r'^```\n?', '', corrected)
        corrected = re.sub(r'\n?```$', '', corrected)
        
        # Only return corrected if it looks valid
        if corrected and len(corrected) > 10 and "SELECT" in corrected.upper():
            return corrected
        return sql
    except Exception as e:
        print(f"Self-correction failed: {e}")
        return sql

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def clean_json(text):
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        lines = lines[1:] if lines and lines[0].startswith("```") else lines
        lines = lines[:-1] if lines and lines[-1].strip() == "```" else lines
        text = "\n".join(lines).strip()
    return text

def normalize_question(q):
    # Value mapping for common synonyms
    q = q.lower()
    mappings = {
        "vehicle": "car",
        "vehicles": "cars",
        "damaged": "poor",
        "broken": "poor",
        "excellent": "good",
    }
    for old, new in mappings.items():
        q = q.replace(old, new)
    return q

def generate_sql_with_classification(question):
    """Generate SQL with classification-based prompting"""
    
    # Step 1: Classify the query
    query_class = classify_query(question)
    
    # Step 2: Add class-specific instruction
    class_instruction = ""
    if query_class == "EASY":
        class_instruction = "This is an EASY query. Use a simple SELECT with WHERE if needed."
    elif query_class == "MEDIUM":
        class_instruction = "This is a MEDIUM query. You need to JOIN 2 or more tables."
    else:
        class_instruction = "This is a COMPLEX query. You may need subqueries, HAVING, or complex date logic. Use LEFT JOIN when appropriate."
    
    # Step 3: Build messages
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    
    # Add chat history
    for turn in st.session_state.get("chat_history", [])[-4:]:  # Reduced from 6 to save tokens
        messages.append({"role": "user", "content": turn["question"]})
        messages.append({
            "role": "assistant",
            "content": json.dumps({
                "sql": turn["sql"],
                "explanation": turn["explanation"],
                "columns_used": []
            })
        })
    
    # Add current question with classification hint
    enhanced_question = f"{class_instruction}\n\nQuestion: {normalize_question(question)}"
    messages.append({"role": "user", "content": enhanced_question})
    
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        temperature=0
    )
    
    raw = response.choices[0].message.content.strip()
    cleaned = clean_json(raw)
    
    try:
        data = json.loads(cleaned)
        sql = data.get("sql", "").strip()
        explanation = data.get("explanation", "").strip()
        columns_used = data.get("columns_used", [])
        
        # Step 4: Apply self-correction
        sql = self_correct_sql(sql, question)
        
        return sql, explanation, columns_used, raw
    except json.JSONDecodeError as e:
        return None, None, [], f"JSON error: {e}\n\nRaw:\n{raw}"

# ============================================================================
# POST-PROCESSING FIXES (Additional accuracy boost)
# ============================================================================

def apply_post_processing_fixes(sql):
    """Apply rule-based fixes to common SQL errors"""
    
    if not sql:
        return sql
    
    sql_upper = sql.upper()
    sql_lower = sql.lower()
    
    # Fix 1: Add missing ROUND to AVG or SUM for money
    if "AVG(" in sql_upper and "ROUND(" not in sql_upper:
        if "FARE" in sql_upper or "AMOUNT" in sql_upper or "COST" in sql_upper:
            sql = re.sub(r'AVG\(([^)]+)\)', r'ROUND(AVG(\1), 2)', sql, flags=re.IGNORECASE)
    
    if "SUM(" in sql_upper and "ROUND(" not in sql_upper and "COUNT" not in sql_upper:
        if "FARE" in sql_upper or "AMOUNT" in sql_upper or "COST" in sql_upper:
            sql = re.sub(r'SUM\(([^)]+)\)', r'ROUND(SUM(\1), 2)', sql, flags=re.IGNORECASE)
    
    # Fix 2: Ensure COUNT(*) has alias
    if "COUNT(*)" in sql_upper and "AS" not in sql_upper[sql_upper.find("COUNT(*)"):sql_upper.find("COUNT(*)")+20]:
        sql = re.sub(r'COUNT\(\*\)', 'COUNT(*) AS total', sql, flags=re.IGNORECASE)
    
    # Fix 3: Fix common column name errors
    fixes = [
        ("price", "total_fare"),
        ("revenue", "total_fare"),
        ("role = 'driver'", "is_driver = 1"),
        ("status = 'active'", "is_active = 1"),
        ("transactions", "trips"),
        ("rides", "trips"),
    ]
    
    for wrong, correct in fixes:
        sql = re.sub(wrong, correct, sql, flags=re.IGNORECASE)
    
    # Fix 4: Ensure LIMIT is present for "most" or "top" queries
    if any(word in sql_lower for word in ["most", "top", "highest", "largest"]):
        if "limit" not in sql_lower:
            sql = sql.rstrip(';') + " LIMIT 10;"
    
    return sql

# ============================================================================
# ORIGINAL FUNCTIONS (Preserved)
# ============================================================================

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
User asked: {question}

Rows returned: {row_count}

Sample data: {json.dumps(preview, default=str)}

Write a short, natural answer. Be direct and human-like. Do NOT mention SQL, tables, or JSON.
"""
    
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You answer like a human analyst, not like an AI. Be concise."},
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
        parts.append("🔗 **Join used:** Combines related tables.")
    if "group by" in low:
        parts.append("📊 **Grouping:** Groups records to calculate summaries.")
    if "order by" in low:
        parts.append("📋 **Sorting:** Orders results by relevant values.")
    if any(x in low for x in ["count(", "sum(", "avg(", "min(", "max("]):
        parts.append("🔢 **Aggregation:** Calculates counts, totals, or averages.")
    if "where" in low:
        parts.append("🎯 **Filtering:** Filters records based on criteria.")
    if columns_used:
        parts.append(f"📌 **Fields used:** {', '.join(columns_used)}")
    
    if not parts:
        parts.append("ℹ️ Retrieves matching records based on your question.")
    
    return "\n\n".join(parts)

# ============================================================================
# UI FUNCTIONS (Preserved)
# ============================================================================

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

def render_dashboard_ui():
    st.title("📊 RideShare Dashboard")
    st.caption("Analytics dashboard for trips, revenue, drivers, and locations.")
    
    try:
        trips = load_table("trips")
        drivers = load_table("drivers")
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

# ============================================================================
# STREAMLIT MAIN APP
# ============================================================================

st.set_page_config(page_title="RideShare AI Assistant (Improved)", layout="wide", page_icon="🚗")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "query_input" not in st.session_state:
    st.session_state.query_input = ""

if "auto_submit_question" not in st.session_state:
    st.session_state.auto_submit_question = False

# Sidebar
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
        c2.metric("Completed", s["completed_trips"])
        st.metric("Revenue", f"${s['total_revenue']:,.2f}")
    except Exception:
        st.warning("Could not load database stats.")
    
    st.markdown("---")
    st.subheader("💡 Example Questions")
    
    examples = [
        "Show all active drivers",
        "How many completed trips are there?",
        "Which drivers have the highest revenue?",
        "Show failed payments",
        "Which riders have taken the most trips?",
        "Show drivers with no trips",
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

# Main tabs
main_tab1, main_tab2, main_tab3 = st.tabs(["💬 NL2SQL Query", "🚗 RideShare Overview", "📊 Dashboard"])

# Tab 1: NL2SQL Query
with main_tab1:
    st.title("🚗 Natural Language RideShare Query")
    st.caption("Ask questions about your Uber / RideShare data in plain English.")
    
    if st.session_state.chat_history:
        st.subheader("💬 Conversation History")
        for turn in st.session_state.chat_history[-5:]:
            with st.chat_message("user"):
                st.write(turn["question"])
            with st.chat_message("assistant"):
                if turn.get("chat_answer"):
                    st.write(turn["chat_answer"])
                st.code(turn["sql"], language="sql")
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
            with st.spinner("Analyzing query..."):
                sql, explanation, columns_used, raw = generate_sql_with_classification(question)
            
            if not sql:
                st.error("The model did not return a valid response.")
                st.code(raw)
            else:
                t1, t2, t3 = st.tabs(["💬 Answer & Results", "🔍 SQL", "💡 Explainability"])
                
                with t2:
                    st.subheader("Generated SQL")
                    st.code(sql, language="sql")
                    st.info(f"**What this does:** {explanation}")
                
                with t3:
                    st.subheader("Why was this query generated?")
                    st.markdown(build_explainability(sql, columns_used))
                
                ok, msg = validate_sql(sql)
                if not ok:
                    with t1:
                        st.error(f"⛔ {msg}")
                else:
                    try:
                        df = run_query(sql)
                        chat_answer = build_chat_response(question, df, sql, explanation)
                        
                        with t1:
                            st.subheader("💬 Answer")
                            st.success(chat_answer)
                            st.markdown("---")
                            st.subheader(f"📋 Data Results — {len(df)} row(s)")
                            if df.empty:
                                st.info("No records matched your query.")
                            else:
                                st.dataframe(df, use_container_width=True, height=400)
                                st.download_button("⬇️ Download CSV", df.to_csv(index=False).encode(), "results.csv", "text/csv")
                        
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

with main_tab2:
    render_overview_ui()

with main_tab3:
    render_dashboard_ui()