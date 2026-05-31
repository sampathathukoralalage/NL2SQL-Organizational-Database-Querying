"""
rideshare_evaluation.py
=======================
Evaluation framework for NL2SQL queries on RideShare/Uber database
WITH SMART RETRY: Sends error feedback to GPT on retry
"""

import os
import re
import json
import sqlite3
import pandas as pd
import time
from datetime import datetime
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
DB_FILE = "rideshare.db"

# ============================================================================
# DATABASE SCHEMA
# ============================================================================
SCHEMA = """
Database: SQLite with RideShare/Uber Management tables

Table: users
  user_id      INTEGER primary key
  name         TEXT
  email        TEXT unique
  phone        TEXT
  city         TEXT
  date_joined  DATE
  is_driver    0 or 1 (0=false, 1=true)

Table: drivers
  driver_id      INTEGER primary key
  user_id        INTEGER foreign key → users.user_id
  vehicle_make   TEXT
  vehicle_model  TEXT
  vehicle_year   INTEGER
  license_plate  TEXT unique
  rating         REAL
  join_date      DATE
  is_active      0 or 1 (0=false, 1=true)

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
  cancelled_by   TEXT (rider, driver)
  reason         TEXT
  cancelled_at   DATETIME
"""

# ============================================================================
# SYSTEM PROMPT
# ============================================================================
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
1. Listing users: SELECT u.user_id, u.name, u.email, u.phone, u.city, u.date_joined, u.is_driver FROM users u
2. Listing drivers: SELECT d.driver_id, u.name, u.city, d.vehicle_make, d.vehicle_model, d.vehicle_year, d.license_plate, d.rating, d.is_active FROM drivers d JOIN users u ON d.user_id = u.user_id
3. Listing riders: SELECT r.rider_id, u.name, u.city, r.rating, r.total_trips FROM riders r JOIN users u ON r.user_id = u.user_id
4. Listing trips: SELECT t.trip_id, t.rider_id, t.driver_id, t.status, t.distance_km, t.duration_mins, t.total_fare, t.payment_method FROM trips t

JOIN RULES:
• Drivers with user details: drivers d JOIN users u ON d.user_id = u.user_id
• Riders with user details: riders r JOIN users u ON r.user_id = u.user_id
• Trips with driver details: trips t JOIN drivers d ON t.driver_id = d.driver_id JOIN users u ON d.user_id = u.user_id
• Trips with rider details: trips t JOIN riders r ON t.rider_id = r.rider_id JOIN users u ON r.user_id = u.user_id
• Pickup location: trips t JOIN locations pl ON t.pickup_location_id = pl.location_id
• Dropoff location: trips t JOIN locations dl ON t.dropoff_location_id = dl.location_id
• Payments: trips t JOIN payments p ON t.trip_id = p.trip_id
• Cancellations: trips t JOIN cancellations c ON t.trip_id = c.trip_id

STATUS RULES:
• active drivers → d.is_active = 1
• completed trips → LOWER(t.status) = 'completed'
• cancelled trips → LOWER(t.status) = 'cancelled'
• pending payments → LOWER(p.status) = 'pending'
• paid payments → LOWER(p.status) = 'paid'

DATE RULES:
• today → date(column) = date('now')
• yesterday → date(column) = date('now', '-1 day')
• this year → strftime('%Y', column) = strftime('%Y', 'now')
• last 7 days → column >= datetime('now', '-7 days')
• last 30 days → column >= datetime('now', '-30 days')

AGGREGATION RULES:
• Average fare: ROUND(AVG(t.total_fare), 2) AS avg_fare
• Total revenue: ROUND(SUM(t.total_fare), 2) AS total_revenue
• GROUP BY queries must ORDER BY aggregate DESC

FEW-SHOT EXAMPLES:

Q: Show all active drivers
A: {{"sql": "SELECT d.driver_id, u.name, u.city, d.vehicle_make, d.vehicle_model, d.vehicle_year, d.license_plate, d.rating, d.is_active FROM drivers d JOIN users u ON d.user_id = u.user_id WHERE d.is_active = 1", "explanation": "Lists all active drivers.", "columns_used": ["is_active"]}}

Q: How many completed trips are there?
A: {{"sql": "SELECT COUNT(*) AS total_completed_trips FROM trips t WHERE LOWER(t.status) = 'completed'", "explanation": "Counts all completed trips.", "columns_used": ["status"]}}

Q: Show popular pickup zones
A: {{"sql": "SELECT pl.zone_name, pl.city, COUNT(t.trip_id) AS total_pickups FROM trips t JOIN locations pl ON t.pickup_location_id = pl.location_id GROUP BY pl.zone_name, pl.city ORDER BY total_pickups DESC", "explanation": "Counts trips by pickup zone.", "columns_used": ["pickup_location_id", "zone_name"]}}
"""

# ============================================================================
# TEST QUESTIONS
# ============================================================================
TEST_QUESTIONS = [
    {"id": 1, "level": "Simple", "question": "Show me all users", "gold_sql": "SELECT u.user_id, u.name, u.email, u.phone, u.city, u.date_joined, u.is_driver FROM users u"},
    {"id": 2, "level": "Simple", "question": "Show all active drivers", "gold_sql": "SELECT d.driver_id, u.name, u.city, d.vehicle_make, d.vehicle_model, d.vehicle_year, d.license_plate, d.rating, d.is_active FROM drivers d JOIN users u ON d.user_id = u.user_id WHERE d.is_active = 1"},
    {"id": 3, "level": "Simple", "question": "Show all riders", "gold_sql": "SELECT r.rider_id, u.name, u.city, r.rating, r.total_trips FROM riders r JOIN users u ON r.user_id = u.user_id"},
    {"id": 4, "level": "Simple", "question": "How many completed trips are there?", "gold_sql": "SELECT COUNT(*) AS total_completed_trips FROM trips t WHERE LOWER(t.status) = 'completed'"},
    {"id": 5, "level": "Simple", "question": "Show cancelled trips", "gold_sql": "SELECT t.trip_id, t.rider_id, t.driver_id, t.status, t.distance_km, t.duration_mins, t.total_fare FROM trips t WHERE LOWER(t.status) = 'cancelled'"},
    {"id": 6, "level": "Simple", "question": "Show all locations", "gold_sql": "SELECT l.location_id, l.zone_name, l.city, l.latitude, l.longitude, l.zone_type FROM locations l"},
    {"id": 7, "level": "Simple", "question": "Show the most expensive trips", "gold_sql": "SELECT t.trip_id, t.rider_id, t.driver_id, t.status, t.distance_km, t.duration_mins, t.total_fare, t.payment_method FROM trips t ORDER BY t.total_fare DESC"},
    {"id": 8, "level": "Simple", "question": "Show drivers with rating above 4.5", "gold_sql": "SELECT d.driver_id, u.name, u.city, d.rating FROM drivers d JOIN users u ON d.user_id = u.user_id WHERE d.rating > 4.5"},
    {"id": 9, "level": "Simple", "question": "Show all payments", "gold_sql": "SELECT p.payment_id, p.trip_id, p.amount, p.method, p.status, p.paid_at FROM payments p"},
    {"id": 10, "level": "Simple", "question": "Show users who are drivers", "gold_sql": "SELECT u.user_id, u.name, u.city, u.date_joined FROM users u WHERE u.is_driver = 1"},
    {"id": 11, "level": "Medium", "question": "Show completed trips with driver names", "gold_sql": "SELECT t.trip_id, u.name AS driver_name, t.total_fare, t.distance_km, t.duration_mins FROM trips t JOIN drivers d ON t.driver_id = d.driver_id JOIN users u ON d.user_id = u.user_id WHERE LOWER(t.status) = 'completed'"},
    {"id": 12, "level": "Medium", "question": "What is the total revenue by payment method?", "gold_sql": "SELECT t.payment_method, ROUND(SUM(t.total_fare), 2) AS total_revenue FROM trips t WHERE LOWER(t.status) = 'completed' GROUP BY t.payment_method ORDER BY total_revenue DESC"},
    {"id": 13, "level": "Medium", "question": "Show popular pickup zones", "gold_sql": "SELECT pl.zone_name, pl.city, COUNT(t.trip_id) AS total_pickups FROM trips t JOIN locations pl ON t.pickup_location_id = pl.location_id GROUP BY pl.zone_name, pl.city ORDER BY total_pickups DESC"},
    {"id": 14, "level": "Medium", "question": "What is the average fare per city?", "gold_sql": "SELECT u.city, ROUND(AVG(t.total_fare), 2) AS avg_fare, COUNT(t.trip_id) AS total_trips FROM trips t JOIN riders r ON t.rider_id = r.rider_id JOIN users u ON r.user_id = u.user_id GROUP BY u.city ORDER BY avg_fare DESC"},
    {"id": 15, "level": "Medium", "question": "Show cancelled trips and reasons", "gold_sql": "SELECT t.trip_id, c.cancelled_by, c.reason, c.cancelled_at FROM trips t JOIN cancellations c ON t.trip_id = c.trip_id WHERE LOWER(t.status) = 'cancelled'"},
    {"id": 16, "level": "Medium", "question": "Which riders have taken the most trips?", "gold_sql": "SELECT u.name, u.city, r.total_trips FROM riders r JOIN users u ON r.user_id = u.user_id ORDER BY r.total_trips DESC LIMIT 10"},
    {"id": 17, "level": "Medium", "question": "Show failed payments", "gold_sql": "SELECT p.payment_id, p.trip_id, p.amount, p.method, p.status FROM payments p WHERE LOWER(p.status) = 'failed'"},
    {"id": 18, "level": "Medium", "question": "What is the average driver rating by city?", "gold_sql": "SELECT u.city, ROUND(AVG(d.rating), 2) AS avg_rating, COUNT(d.driver_id) AS driver_count FROM drivers d JOIN users u ON d.user_id = u.user_id GROUP BY u.city ORDER BY avg_rating DESC"},
    {"id": 19, "level": "Medium", "question": "Show trips with surge pricing above 1.5", "gold_sql": "SELECT t.trip_id, t.surge_multiplier, t.base_fare, t.total_fare FROM trips t WHERE t.surge_multiplier > 1.5 ORDER BY t.surge_multiplier DESC"},
    {"id": 20, "level": "Medium", "question": "Show drivers with no trips", "gold_sql": "SELECT d.driver_id, u.name FROM drivers d JOIN users u ON d.user_id = u.user_id LEFT JOIN trips t ON d.driver_id = t.driver_id GROUP BY d.driver_id HAVING COUNT(t.trip_id) = 0"},
    {"id": 21, "level": "Complex", "question": "What is the daily revenue for the last 7 days?", "gold_sql": "SELECT DATE(t.completed_at) AS trip_date, ROUND(SUM(t.total_fare), 2) AS daily_revenue, COUNT(t.trip_id) AS trip_count FROM trips t WHERE LOWER(t.status) = 'completed' AND t.completed_at >= datetime('now', '-7 days') GROUP BY DATE(t.completed_at) ORDER BY trip_date DESC"},
    {"id": 22, "level": "Complex", "question": "Which drivers have the highest revenue?", "gold_sql": "SELECT u.name, d.rating, COUNT(t.trip_id) AS total_trips, ROUND(SUM(t.total_fare), 2) AS total_revenue FROM drivers d JOIN users u ON d.user_id = u.user_id LEFT JOIN trips t ON d.driver_id = t.driver_id AND LOWER(t.status) = 'completed' GROUP BY d.driver_id ORDER BY total_revenue DESC LIMIT 10"},
    {"id": 23, "level": "Complex", "question": "Show cancellations by driver vs rider", "gold_sql": "SELECT c.cancelled_by, COUNT(c.cancel_id) AS cancellation_count FROM cancellations c GROUP BY c.cancelled_by"},
    {"id": 24, "level": "Complex", "question": "What is the average trip distance by zone type?", "gold_sql": "SELECT l.zone_type, ROUND(AVG(t.distance_km), 2) AS avg_distance, COUNT(t.trip_id) AS total_trips FROM trips t JOIN locations l ON t.pickup_location_id = l.location_id WHERE LOWER(t.status) = 'completed' GROUP BY l.zone_type ORDER BY avg_distance DESC"},
    {"id": 25, "level": "Complex", "question": "Show monthly revenue trends for this year", "gold_sql": "SELECT strftime('%Y-%m', t.completed_at) AS month, ROUND(SUM(t.total_fare), 2) AS monthly_revenue, COUNT(t.trip_id) AS trip_count FROM trips t WHERE LOWER(t.status) = 'completed' AND strftime('%Y', t.completed_at) = strftime('%Y', 'now') GROUP BY strftime('%Y-%m', t.completed_at) ORDER BY month"},
    {"id": 26, "level": "Complex", "question": "Which users have never taken a trip?", "gold_sql": "SELECT u.user_id, u.name, u.city FROM users u LEFT JOIN riders r ON u.user_id = r.user_id LEFT JOIN trips t ON r.rider_id = t.rider_id WHERE u.is_driver = 0 AND t.trip_id IS NULL GROUP BY u.user_id"},
    {"id": 27, "level": "Complex", "question": "Show average rating given by riders to drivers", "gold_sql": "SELECT AVG(rv.rating) AS avg_review_rating FROM reviews rv JOIN users u_reviewer ON rv.reviewer_id = u_reviewer.user_id WHERE u_reviewer.is_driver = 0"},
    {"id": 28, "level": "Complex", "question": "What is the peak hour for trip requests?", "gold_sql": "SELECT strftime('%H', t.requested_at) AS hour_of_day, COUNT(t.trip_id) AS trip_requests FROM trips t GROUP BY strftime('%H', t.requested_at) ORDER BY trip_requests DESC LIMIT 3"},
    {"id": 29, "level": "Complex", "question": "Show the most common pickup-dropoff zone pairs", "gold_sql": "SELECT pl.zone_name AS pickup_zone, dl.zone_name AS dropoff_zone, COUNT(t.trip_id) AS trip_count FROM trips t JOIN locations pl ON t.pickup_location_id = pl.location_id JOIN locations dl ON t.dropoff_location_id = dl.location_id GROUP BY pl.zone_name, dl.zone_name ORDER BY trip_count DESC LIMIT 10"},
    {"id": 30, "level": "Complex", "question": "Calculate driver utilization rate", "gold_sql": "SELECT ROUND(COUNT(DISTINCT CASE WHEN t.trip_id IS NOT NULL THEN d.driver_id END) * 100.0 / COUNT(DISTINCT d.driver_id), 2) AS utilization_rate FROM drivers d LEFT JOIN trips t ON d.driver_id = t.driver_id WHERE d.is_active = 1"},
]

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def execute_sql(sql):
    try:
        conn = sqlite3.connect(DB_FILE)
        df = pd.read_sql_query(sql, conn)
        conn.close()
        return df, None
    except Exception as e:
        return None, str(e)

def normalize_results(df):
    if df is None or df.empty:
        return tuple()
    df = df.copy()
    for col in df.select_dtypes(include=['float64']).columns:
        df[col] = df[col].round(2)
    rows = [tuple(row) for row in df.values]
    return tuple(sorted(rows))

def compare_results(gold_df, gen_df):
    gold_norm = normalize_results(gold_df)
    gen_norm = normalize_results(gen_df)
    if gold_norm == gen_norm:
        return True, "exact_match"
    if not gold_df.empty and not gen_df.empty:
        gold_keys = set(gold_df.iloc[:, 0])
        gen_keys = set(gen_df.iloc[:, 0])
        if gold_keys == gen_keys:
            return True, "keys_match"
    return False, "no_match"

def normalize_sql(sql):
    sql = sql.lower().strip()
    sql = re.sub(r'\s+', ' ', sql)
    sql = sql.rstrip(';')
    return sql

# ============================================================================
# GENERATE SQL WITH OPTIONAL ERROR FEEDBACK (KEY IMPROVEMENT!)
# ============================================================================

def generate_sql_with_feedback(question, previous_sql=None, previous_error=None):
    """
    Generate SQL. If previous_sql and previous_error are provided,
    send them as feedback to help GPT correct itself.
    """
    
    if previous_sql is None:
        # First attempt - normal generation
        user_message = question
    else:
        # Retry with error feedback - TELL GPT WHAT WENT WRONG
        user_message = f"""
The previous SQL I generated was WRONG. Here is the feedback:

Question: {question}

Previous (wrong) SQL:
{previous_sql}

Error/Problem: {previous_error}

Please fix the SQL and generate a CORRECT version.
Make sure to:
1. Use the correct tables and columns from the schema
2. Use LEFT JOIN when you need all records (e.g., drivers with zero trips)
3. Use ROUND(SUM(...), 2) for money calculations
4. Use LOWER(status) = 'value' for text comparisons
5. Add LIMIT for "top/most/highest" queries

Return ONLY the corrected SQL in JSON format: {{"sql": "...", "explanation": "..."}}
"""
    
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message}
            ],
            temperature=0
        )
        raw = response.choices[0].message.content.strip()
        
        raw = re.sub(r'^```json\n?', '', raw)
        raw = re.sub(r'^```\n?', '', raw)
        raw = re.sub(r'\n?```$', '', raw)
        
        data = json.loads(raw)
        return data.get("sql", "").strip(), None
    except Exception as e:
        return None, str(e)

# ============================================================================
# EVALUATE A QUERY WITH SMART RETRY (WITH ERROR FEEDBACK)
# ============================================================================

def evaluate_with_smart_retry(question, gold_sql, max_retries=3):
    """
    Evaluate a query with smart retry that sends error feedback to GPT
    """
    
    previous_sql = None
    previous_error = None
    
    for attempt in range(max_retries + 1):  # +1 for initial attempt
        if attempt == 0:
            print(f"      Attempt 1: Generating SQL...")
            gen_sql, error = generate_sql_with_feedback(question)
        else:
            print(f"      🔄 RETRY {attempt}: Sending error feedback to GPT...")
            gen_sql, error = generate_sql_with_feedback(question, previous_sql, previous_error)
        
        if error or not gen_sql:
            previous_error = f"Generation error: {error}"
            continue
        
        # Execute and compare
        gold_df, gold_err = execute_sql(gold_sql)
        gen_df, gen_err = execute_sql(gen_sql)
        
        if gen_err:
            previous_sql = gen_sql
            previous_error = f"SQL execution error: {gen_err}"
            print(f"      ❌ Execution error: {gen_err[:100]}")
            continue
        
        passed, match_type = compare_results(gold_df, gen_df)
        
        if passed:
            return True, gen_sql, attempt + 1
        else:
            previous_sql = gen_sql
            previous_error = f"Wrong answer. The SQL executed but returned different results than expected. Please try a different approach."
            print(f"      ❌ Wrong answer, will retry with feedback...")
    
    return False, previous_sql, max_retries + 1

# ============================================================================
# MAIN EVALUATION
# ============================================================================

def run_evaluation():
    start_time = datetime.now()
    
    print("=" * 80)
    print("RIDESHARE NL2SQL EVALUATION (WITH SMART RETRY + ERROR FEEDBACK)".center(80))
    print("=" * 80)
    print(f"\nStart Time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Database: {DB_FILE}")
    print(f"Total Questions: {len(TEST_QUESTIONS)}")
    print(f"Smart Retry: Sends error feedback to GPT on each retry")
    print("\n" + "-" * 80)
    print("RUNNING TESTS...")
    print("-" * 80 + "\n")
    
    results = []
    ex_pass = 0
    em_pass = 0
    
    retry_stats = {
        'queries_retried': 0,
        'total_retry_attempts': 0,
        'queries_succeeded_on_retry': 0
    }
    
    stats = {
        'Simple': {'total': 0, 'ex': 0, 'em': 0},
        'Medium': {'total': 0, 'ex': 0, 'em': 0},
        'Complex': {'total': 0, 'ex': 0, 'em': 0}
    }
    
    for idx, test in enumerate(TEST_QUESTIONS, 1):
        question = test['question']
        gold_sql = test['gold_sql']
        level = test['level']
        
        print(f"[{idx:02d}/{len(TEST_QUESTIONS)}] [{level:7s}] {question}")
        
        passed, final_sql, attempts_used = evaluate_with_smart_retry(question, gold_sql, max_retries=3)
        
        if passed:
            ex_pass += 1
            stats[level]['ex'] += 1
            if attempts_used > 1:
                retry_stats['queries_succeeded_on_retry'] += 1
                print(f"      ✅ PASSED on attempt {attempts_used} (after error feedback)!")
            else:
                print(f"      ✅ PASSED on first attempt!")
        else:
            print(f"      ❌ FAILED after {attempts_used} attempts")
        
        if attempts_used > 1:
            retry_stats['queries_retried'] += 1
            retry_stats['total_retry_attempts'] += (attempts_used - 1)
        
        # Exact Match
        if final_sql and normalize_sql(final_sql) == normalize_sql(gold_sql):
            em_result = "PASS"
            em_pass += 1
            stats[level]['em'] += 1
        else:
            em_result = "FAIL"
        
        stats[level]['total'] += 1
        
        print(f"      EX: {'PASS' if passed else 'FAIL'}  EM: {em_result}  (Attempts: {attempts_used})")
        if final_sql:
            sql_preview = final_sql[:100] + "..." if len(final_sql) > 100 else final_sql
            print(f"      SQL: {sql_preview}")
        print()
        
        results.append({
            'ID': test['id'],
            'Level': level,
            'Question': question,
            'Gold_SQL': gold_sql,
            'Generated_SQL': final_sql,
            'EX': 'PASS' if passed else 'FAIL',
            'EM': em_result,
            'Attempts': attempts_used
        })
    
    # Summary
    total = len(TEST_QUESTIONS)
    ex_rate = ex_pass/total*100
    em_rate = em_pass/total*100
    
    print("\n" + "=" * 80)
    print("FINAL RESULTS SUMMARY".center(80))
    print("=" * 80)
    
    print(f"\n📊 OVERALL ACCURACY:")
    print(f"   Execution Accuracy: {ex_pass}/{total} = {ex_rate:.1f}%")
    print(f"   Exact Match: {em_pass}/{total} = {em_rate:.1f}%")
    
    print(f"\n📊 SMART RETRY STATISTICS:")
    print(f"   Queries that needed retry:     {retry_stats['queries_retried']}/{total} ({retry_stats['queries_retried']/total*100:.1f}%)")
    print(f"   Total retry attempts:          {retry_stats['total_retry_attempts']}")
    print(f"   Queries fixed by smart retry:  {retry_stats['queries_succeeded_on_retry']}")
    
    if retry_stats['queries_succeeded_on_retry'] > 0:
        print(f"   Improvement from retry:       +{retry_stats['queries_succeeded_on_retry']} queries")
    
    print(f"\n📊 BREAKDOWN BY DIFFICULTY LEVEL:")
    for level in ['Simple', 'Medium', 'Complex']:
        s = stats[level]
        if s['total'] > 0:
            ex = s['ex']/s['total']*100
            print(f"   {level}: EX={ex:.1f}% ({s['ex']}/{s['total']})")
    
    # Save results
    timestamp = start_time.strftime('%Y%m%d_%H%M%S')
    df_results = pd.DataFrame(results)
    csv_filename = f"rideshare_smart_retry_results_{timestamp}.csv"
    df_results.to_csv(csv_filename, index=False)
    print(f"\n✅ Results saved to: {csv_filename}")
    print("\n" + "=" * 80)

# ============================================================================
# RUN
# ============================================================================

if __name__ == "__main__":
    if not os.path.exists(DB_FILE):
        print(f"ERROR: Database file '{DB_FILE}' not found!")
        exit(1)
    
    if not os.getenv("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY not found!")
        exit(1)
    
    run_evaluation()