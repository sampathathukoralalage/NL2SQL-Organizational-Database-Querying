"""
zero_shot_evaluation_rideshare.py
=================================
Zero-shot evaluation for RideShare database - NO system prompt, NO examples
Tests NL2SQL performance without any guidance
"""

import os
import re
import json
import sqlite3
import pandas as pd
from datetime import datetime
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
DB_FILE = "rideshare.db"

# ============================================================================
# TEST QUESTIONS (30 questions covering Simple, Medium, Complex)
# ============================================================================
TEST_QUESTIONS = [
    # SIMPLE (Basic single-table or simple condition)
    {
        "id": 1,
        "level": "Simple",
        "question": "Show me all users",
        "gold_sql": "SELECT u.user_id, u.name, u.email, u.phone, u.city, u.date_joined, u.is_driver FROM users u"
    },
    {
        "id": 2,
        "level": "Simple",
        "question": "Show all active drivers",
        "gold_sql": "SELECT d.driver_id, u.name, u.city, d.vehicle_make, d.vehicle_model, d.vehicle_year, d.license_plate, d.rating, d.is_active FROM drivers d JOIN users u ON d.user_id = u.user_id WHERE d.is_active = 1"
    },
    {
        "id": 3,
        "level": "Simple",
        "question": "Show all riders",
        "gold_sql": "SELECT r.rider_id, u.name, u.city, r.rating, r.total_trips FROM riders r JOIN users u ON r.user_id = u.user_id"
    },
    {
        "id": 4,
        "level": "Simple",
        "question": "How many completed trips are there?",
        "gold_sql": "SELECT COUNT(*) AS total_completed_trips FROM trips t WHERE LOWER(t.status) = 'completed'"
    },
    {
        "id": 5,
        "level": "Simple",
        "question": "Show cancelled trips",
        "gold_sql": "SELECT t.trip_id, t.rider_id, t.driver_id, t.status, t.distance_km, t.duration_mins, t.total_fare FROM trips t WHERE LOWER(t.status) = 'cancelled'"
    },
    {
        "id": 6,
        "level": "Simple",
        "question": "Show all locations",
        "gold_sql": "SELECT l.location_id, l.zone_name, l.city, l.latitude, l.longitude, l.zone_type FROM locations l"
    },
    {
        "id": 7,
        "level": "Simple",
        "question": "Show the most expensive trips",
        "gold_sql": "SELECT t.trip_id, t.rider_id, t.driver_id, t.status, t.distance_km, t.duration_mins, t.total_fare, t.payment_method FROM trips t ORDER BY t.total_fare DESC"
    },
    {
        "id": 8,
        "level": "Simple",
        "question": "Show drivers with rating above 4.5",
        "gold_sql": "SELECT d.driver_id, u.name, u.city, d.rating FROM drivers d JOIN users u ON d.user_id = u.user_id WHERE d.rating > 4.5"
    },
    {
        "id": 9,
        "level": "Simple",
        "question": "Show all payments",
        "gold_sql": "SELECT p.payment_id, p.trip_id, p.amount, p.method, p.status, p.paid_at FROM payments p"
    },
    {
        "id": 10,
        "level": "Simple",
        "question": "Show users who are drivers",
        "gold_sql": "SELECT u.user_id, u.name, u.city, u.date_joined FROM users u WHERE u.is_driver = 1"
    },
    
    # MEDIUM (2+ conditions or joins)
    {
        "id": 11,
        "level": "Medium",
        "question": "Show completed trips with driver names",
        "gold_sql": "SELECT t.trip_id, u.name AS driver_name, t.total_fare, t.distance_km, t.duration_mins FROM trips t JOIN drivers d ON t.driver_id = d.driver_id JOIN users u ON d.user_id = u.user_id WHERE LOWER(t.status) = 'completed'"
    },
    {
        "id": 12,
        "level": "Medium",
        "question": "What is the total revenue by payment method?",
        "gold_sql": "SELECT t.payment_method, ROUND(SUM(t.total_fare), 2) AS total_revenue FROM trips t WHERE LOWER(t.status) = 'completed' GROUP BY t.payment_method ORDER BY total_revenue DESC"
    },
    {
        "id": 13,
        "level": "Medium",
        "question": "Show popular pickup zones",
        "gold_sql": "SELECT pl.zone_name, pl.city, COUNT(t.trip_id) AS total_pickups FROM trips t JOIN locations pl ON t.pickup_location_id = pl.location_id GROUP BY pl.zone_name, pl.city ORDER BY total_pickups DESC"
    },
    {
        "id": 14,
        "level": "Medium",
        "question": "What is the average fare per city?",
        "gold_sql": "SELECT u.city, ROUND(AVG(t.total_fare), 2) AS avg_fare, COUNT(t.trip_id) AS total_trips FROM trips t JOIN riders r ON t.rider_id = r.rider_id JOIN users u ON r.user_id = u.user_id GROUP BY u.city ORDER BY avg_fare DESC"
    },
    {
        "id": 15,
        "level": "Medium",
        "question": "Show cancelled trips and reasons",
        "gold_sql": "SELECT t.trip_id, c.cancelled_by, c.reason, c.cancelled_at FROM trips t JOIN cancellations c ON t.trip_id = c.trip_id WHERE LOWER(t.status) = 'cancelled'"
    },
    {
        "id": 16,
        "level": "Medium",
        "question": "Which riders have taken the most trips?",
        "gold_sql": "SELECT u.name, u.city, r.total_trips FROM riders r JOIN users u ON r.user_id = u.user_id ORDER BY r.total_trips DESC LIMIT 10"
    },
    {
        "id": 17,
        "level": "Medium",
        "question": "Show failed payments",
        "gold_sql": "SELECT p.payment_id, p.trip_id, p.amount, p.method, p.status FROM payments p WHERE LOWER(p.status) = 'failed'"
    },
    {
        "id": 18,
        "level": "Medium",
        "question": "What is the average driver rating by city?",
        "gold_sql": "SELECT u.city, ROUND(AVG(d.rating), 2) AS avg_rating, COUNT(d.driver_id) AS driver_count FROM drivers d JOIN users u ON d.user_id = u.user_id GROUP BY u.city ORDER BY avg_rating DESC"
    },
    {
        "id": 19,
        "level": "Medium",
        "question": "Show trips with surge pricing above 1.5",
        "gold_sql": "SELECT t.trip_id, t.surge_multiplier, t.base_fare, t.total_fare FROM trips t WHERE t.surge_multiplier > 1.5 ORDER BY t.surge_multiplier DESC"
    },
    {
        "id": 20,
        "level": "Medium",
        "question": "Show drivers with no trips",
        "gold_sql": "SELECT d.driver_id, u.name FROM drivers d JOIN users u ON d.user_id = u.user_id LEFT JOIN trips t ON d.driver_id = t.driver_id GROUP BY d.driver_id HAVING COUNT(t.trip_id) = 0"
    },
    
    # COMPLEX (multiple joins, aggregations, date functions)
    {
        "id": 21,
        "level": "Complex",
        "question": "What is the daily revenue for the last 7 days?",
        "gold_sql": "SELECT DATE(t.completed_at) AS trip_date, ROUND(SUM(t.total_fare), 2) AS daily_revenue, COUNT(t.trip_id) AS trip_count FROM trips t WHERE LOWER(t.status) = 'completed' AND t.completed_at >= datetime('now', '-7 days') GROUP BY DATE(t.completed_at) ORDER BY trip_date DESC"
    },
    {
        "id": 22,
        "level": "Complex",
        "question": "Which drivers have the highest revenue?",
        "gold_sql": "SELECT u.name, d.rating, COUNT(t.trip_id) AS total_trips, ROUND(SUM(t.total_fare), 2) AS total_revenue FROM drivers d JOIN users u ON d.user_id = u.user_id LEFT JOIN trips t ON d.driver_id = t.driver_id AND LOWER(t.status) = 'completed' GROUP BY d.driver_id ORDER BY total_revenue DESC LIMIT 10"
    },
    {
        "id": 23,
        "level": "Complex",
        "question": "Show cancellations by driver vs rider",
        "gold_sql": "SELECT c.cancelled_by, COUNT(c.cancel_id) AS cancellation_count FROM cancellations c GROUP BY c.cancelled_by"
    },
    {
        "id": 24,
        "level": "Complex",
        "question": "What is the average trip distance by zone type?",
        "gold_sql": "SELECT l.zone_type, ROUND(AVG(t.distance_km), 2) AS avg_distance, COUNT(t.trip_id) AS total_trips FROM trips t JOIN locations l ON t.pickup_location_id = l.location_id WHERE LOWER(t.status) = 'completed' GROUP BY l.zone_type ORDER BY avg_distance DESC"
    },
    {
        "id": 25,
        "level": "Complex",
        "question": "Show monthly revenue trends for this year",
        "gold_sql": "SELECT strftime('%Y-%m', t.completed_at) AS month, ROUND(SUM(t.total_fare), 2) AS monthly_revenue, COUNT(t.trip_id) AS trip_count FROM trips t WHERE LOWER(t.status) = 'completed' AND strftime('%Y', t.completed_at) = strftime('%Y', 'now') GROUP BY strftime('%Y-%m', t.completed_at) ORDER BY month"
    },
    {
        "id": 26,
        "level": "Complex",
        "question": "Which users have never taken a trip?",
        "gold_sql": "SELECT u.user_id, u.name, u.city FROM users u LEFT JOIN riders r ON u.user_id = r.user_id LEFT JOIN trips t ON r.rider_id = t.rider_id WHERE u.is_driver = 0 AND t.trip_id IS NULL GROUP BY u.user_id"
    },
    {
        "id": 27,
        "level": "Complex",
        "question": "Show average rating given by riders to drivers",
        "gold_sql": "SELECT AVG(rv.rating) AS avg_review_rating FROM reviews rv JOIN users u_reviewer ON rv.reviewer_id = u_reviewer.user_id WHERE u_reviewer.is_driver = 0"
    },
    {
        "id": 28,
        "level": "Complex",
        "question": "What is the peak hour for trip requests?",
        "gold_sql": "SELECT strftime('%H', t.requested_at) AS hour_of_day, COUNT(t.trip_id) AS trip_requests FROM trips t GROUP BY strftime('%H', t.requested_at) ORDER BY trip_requests DESC LIMIT 3"
    },
    {
        "id": 29,
        "level": "Complex",
        "question": "Show the most common pickup-dropoff zone pairs",
        "gold_sql": "SELECT pl.zone_name AS pickup_zone, dl.zone_name AS dropoff_zone, COUNT(t.trip_id) AS trip_count FROM trips t JOIN locations pl ON t.pickup_location_id = pl.location_id JOIN locations dl ON t.dropoff_location_id = dl.location_id GROUP BY pl.zone_name, dl.zone_name ORDER BY trip_count DESC LIMIT 10"
    },
    {
        "id": 30,
        "level": "Complex",
        "question": "Calculate driver utilization rate (active drivers with trips vs total active drivers)",
        "gold_sql": "SELECT ROUND(COUNT(DISTINCT CASE WHEN t.trip_id IS NOT NULL THEN d.driver_id END) * 100.0 / COUNT(DISTINCT d.driver_id), 2) AS utilization_rate FROM drivers d LEFT JOIN trips t ON d.driver_id = t.driver_id WHERE d.is_active = 1"
    }
]

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def generate_sql_zero_shot(question):
    """Generate SQL with NO system prompt - just direct instruction"""
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "user", "content": f"Convert this question to SQLite SQL. Return ONLY the SQL query, no explanation: {question}"}
            ],
            temperature=0
        )
        sql = response.choices[0].message.content.strip()
        
        # Remove markdown code blocks if present
        sql = re.sub(r'^```sql\n?', '', sql)
        sql = re.sub(r'^```\n?', '', sql)
        sql = re.sub(r'\n?```$', '', sql)
        sql = re.sub(r'^sql\n?', '', sql, flags=re.IGNORECASE)
        
        # Remove any explanatory text before/after SQL
        lines = sql.split('\n')
        sql_lines = []
        in_sql = False
        for line in lines:
            if re.match(r'^\s*(SELECT|WITH|INSERT|UPDATE|DELETE)', line, re.IGNORECASE):
                in_sql = True
            if in_sql:
                sql_lines.append(line)
        if sql_lines:
            sql = '\n'.join(sql_lines)
        
        return sql
    except Exception as e:
        return f"ERROR: {str(e)}"

def execute_sql(sql):
    """Execute SQL query and return results as DataFrame"""
    try:
        conn = sqlite3.connect(DB_FILE)
        df = pd.read_sql_query(sql, conn)
        conn.close()
        return df, None
    except Exception as e:
        return None, str(e)

def normalize_results(df):
    """Normalize DataFrame for comparison (handle floats, sort)"""
    if df is None or df.empty:
        return tuple()
    
    # Round float columns to 2 decimal places
    df = df.copy()
    for col in df.select_dtypes(include=['float64']).columns:
        df[col] = df[col].round(2)
    
    # Convert to tuple of tuples and sort
    rows = [tuple(row) for row in df.values]
    return tuple(sorted(rows))

def compare_results(gold_df, gen_df):
    """Compare two result DataFrames"""
    gold_normalized = normalize_results(gold_df)
    gen_normalized = normalize_results(gen_df)
    
    if gold_normalized == gen_normalized:
        return True, "exact_match"
    
    # Check if first column matches (trip_id or user_id set)
    if not gold_df.empty and not gen_df.empty:
        gold_keys = set(gold_df.iloc[:, 0])
        gen_keys = set(gen_df.iloc[:, 0])
        if gold_keys == gen_keys:
            return True, "keys_match"
    
    return False, "no_match"

def normalize_sql(sql):
    """Normalize SQL for exact string comparison"""
    sql = sql.lower().strip()
    sql = re.sub(r'\s+', ' ', sql)
    sql = sql.rstrip(';')
    return sql

# ============================================================================
# ZERO-SHOT EVALUATION FUNCTION
# ============================================================================

def run_zero_shot_evaluation():
    """Run zero-shot evaluation without any system prompt"""
    start_time = datetime.now()
    
    print("=" * 80)
    print("ZERO-SHOT NL2SQL EVALUATION - RIDESHARE DATABASE".center(80))
    print("=" * 80)
    print(f"\nStart Time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("Configuration: NO system prompt, NO examples, NO rules")
    print(f"Database: {DB_FILE}")
    print(f"Total Questions: {len(TEST_QUESTIONS)}")
    print("\n" + "-" * 80)
    print("RUNNING ZERO-SHOT TESTS...")
    print("-" * 80 + "\n")
    
    results = []
    ex_pass = 0
    em_pass = 0
    
    # Statistics by level
    stats = {
        'Simple': {'total': 0, 'ex': 0, 'em': 0},
        'Medium': {'total': 0, 'ex': 0, 'em': 0},
        'Complex': {'total': 0, 'ex': 0, 'em': 0}
    }
    
    for idx, test in enumerate(TEST_QUESTIONS, 1):
        print(f"[{idx:02d}/{len(TEST_QUESTIONS)}] [{test['level']:7s}] {test['question']}")
        
        # Generate SQL with zero-shot (no prompt)
        gen_sql = generate_sql_zero_shot(test['question'])
        
        if gen_sql.startswith("ERROR"):
            print(f"      [FAIL] Generation failed: {gen_sql}\n")
            results.append({
                'ID': test['id'],
                'Level': test['level'],
                'Question': test['question'],
                'Generated_SQL': gen_sql,
                'Gold_SQL': test['gold_sql'],
                'EX': 'FAIL',
                'EM': 'FAIL',
                'Match_Type': 'error'
            })
            stats[test['level']]['total'] += 1
            continue
        
        # Execute both queries
        gold_df, gold_err = execute_sql(test['gold_sql'])
        gen_df, gen_err = execute_sql(gen_sql)
        
        # Check Execution Accuracy
        if gold_err:
            ex_result = "WARN"
            match_type = "gold_error"
            print(f"      [WARN] Gold SQL error: {gold_err}")
        elif gen_err:
            ex_result = "FAIL"
            match_type = "gen_error"
            print(f"      [FAIL] Generated SQL error: {gen_err}")
        else:
            passed, match_type = compare_results(gold_df, gen_df)
            if passed:
                ex_result = "PASS"
                ex_pass += 1
                stats[test['level']]['ex'] += 1
            else:
                ex_result = "FAIL"
        
        # Check Exact Match
        if normalize_sql(gen_sql) == normalize_sql(test['gold_sql']):
            em_result = "PASS"
            em_pass += 1
            stats[test['level']]['em'] += 1
        else:
            em_result = "FAIL"
        
        stats[test['level']]['total'] += 1
        
        # Print result
        print(f"      EX: {ex_result}  EM: {em_result}  [{match_type}]")
        
        # Show first 80 chars of generated SQL
        sql_preview = gen_sql[:80] + "..." if len(gen_sql) > 80 else gen_sql
        print(f"      SQL: {sql_preview}\n")
        
        # Store result
        results.append({
            'ID': test['id'],
            'Level': test['level'],
            'Question': test['question'],
            'Generated_SQL': gen_sql,
            'Gold_SQL': test['gold_sql'],
            'EX': ex_result,
            'EM': em_result,
            'Match_Type': match_type
        })
    
    # Print summary
    print_summary(results, ex_pass, em_pass, stats, start_time)
    
    # Save results
    save_results(results, ex_pass, em_pass, stats, start_time)
    
    return results, ex_pass, em_pass, stats

def print_summary(results, ex_pass, em_pass, stats, start_time):
    """Print zero-shot evaluation summary"""
    
    total = len(TEST_QUESTIONS)
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()
    
    print("\n" + "=" * 80)
    print("ZERO-SHOT EVALUATION SUMMARY - RIDESHARE".center(80))
    print("=" * 80)
    
    # Basic Statistics
    print("\n[1] BASIC STATISTICS")
    print("-" * 80)
    print(f"  Total Questions Tested:     {total}")
    print(f"  Execution Time:              {duration:.2f} seconds")
    print(f"  Average Time per Question:   {duration/total:.2f} seconds")
    print(f"  Execution Accuracy (PASS):   {ex_pass}/{total} = {ex_pass/total*100:.1f}%")
    print(f"  Execution Accuracy (FAIL):   {total-ex_pass}/{total} = {(total-ex_pass)/total*100:.1f}%")
    print(f"  Exact Match (PASS):          {em_pass}/{total} = {em_pass/total*100:.1f}%")
    print(f"  Exact Match (FAIL):          {total-em_pass}/{total} = {(total-em_pass)/total*100:.1f}%")
    
    # Breakdown by Difficulty Level
    print("\n[2] BREAKDOWN BY DIFFICULTY LEVEL")
    print("-" * 80)
    print(f"{'Level':<10} {'Total':<8} {'EX Pass':<10} {'EX Rate':<12} {'EM Pass':<10} {'EM Rate':<12}")
    print("-" * 80)
    
    for level in ['Simple', 'Medium', 'Complex']:
        s = stats[level]
        if s['total'] > 0:
            ex_rate = (s['ex']/s['total']*100) if s['total'] > 0 else 0
            em_rate = (s['em']/s['total']*100) if s['total'] > 0 else 0
            print(f"{level:<10} {s['total']:<8} {s['ex']:<10} {ex_rate:>6.1f}%     {s['em']:<10} {em_rate:>6.1f}%")
    
    # Match Type Distribution
    match_types = {}
    for r in results:
        mt = r.get('Match_Type', 'unknown')
        match_types[mt] = match_types.get(mt, 0) + 1
    
    print("\n[3] MATCH TYPE DISTRIBUTION")
    print("-" * 80)
    for match_type, count in match_types.items():
        percentage = (count/total)*100
        print(f"  {match_type:20s}: {count:3d}/{total:3d} ({percentage:5.1f}%)")
    
    # Failed Queries Summary
    failed_ex = [r for r in results if r['EX'] == 'FAIL']
    if failed_ex:
        print("\n[4] FAILED QUERIES (Zero-Shot)")
        print("-" * 80)
        for f in failed_ex[:5]:
            print(f"\n  Q{f['ID']} [{f['Level']}]: {f['Question']}")
            print(f"    Generated: {f['Generated_SQL'][:100]}")
            print(f"    Gold:      {f['Gold_SQL'][:100]}")
    
    print("\n" + "=" * 80)
    print("END OF ZERO-SHOT EVALUATION".center(80))
    print("=" * 80)

def save_results(results, ex_pass, em_pass, stats, start_time):
    """Save results to CSV and text files"""
    
    total = len(TEST_QUESTIONS)
    timestamp = start_time.strftime('%Y%m%d_%H%M%S')
    
    # Save CSV
    df_results = pd.DataFrame(results)
    csv_filename = f"zero_shot_rideshare_results_{timestamp}.csv"
    df_results.to_csv(csv_filename, index=False)
    print(f"\nDetailed results saved to: {csv_filename}")
    
    # Save summary report
    txt_filename = f"zero_shot_rideshare_summary_{timestamp}.txt"
    with open(txt_filename, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("ZERO-SHOT NL2SQL EVALUATION REPORT - RIDESHARE\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Configuration: NO system prompt, NO examples, NO rules\n")
        f.write(f"Database: rideshare.db\n")
        f.write(f"Total Questions: {total}\n")
        f.write(f"Execution Accuracy: {ex_pass}/{total} = {ex_pass/total*100:.1f}%\n")
        f.write(f"Exact Match: {em_pass}/{total} = {em_pass/total*100:.1f}%\n\n")
        
        f.write("Breakdown by Level:\n")
        for level in ['Simple', 'Medium', 'Complex']:
            s = stats[level]
            if s['total'] > 0:
                f.write(f"  {level}: EX={s['ex']}/{s['total']} ({s['ex']/s['total']*100:.1f}%), ")
                f.write(f"EM={s['em']}/{s['total']} ({s['em']/s['total']*100:.1f}%)\n")
        
        f.write("\nFailed Queries (Zero-Shot):\n")
        for r in results:
            if r['EX'] == 'FAIL':
                f.write(f"\nQ{r['ID']} [{r['Level']}]: {r['Question']}\n")
                f.write(f"  Generated: {r['Generated_SQL'][:200]}\n")
                f.write(f"  Gold: {r['Gold_SQL'][:200]}\n")
    
    print(f"Summary report saved to: {txt_filename}")

# ============================================================================
# COMPARISON WITH PROMPTED RESULTS
# ============================================================================

def compare_with_prompted(zero_shot_ex, zero_shot_em):
    """Compare zero-shot results with prompted results from your evaluation"""
    
    print("\n" + "=" * 80)
    print("COMPARISON: PROMPTED vs ZERO-SHOT - RIDESHARE".center(80))
    print("=" * 80)
    
    # These are your prompted results from rideshare_evaluation_results CSV
    # From your file: rideshare_evaluation_results_20260522_003358.csv
    # EX = 23/30 = 76.7%, EM = 7/30 = 23.3%
    prompted_ex = 76.7
    prompted_em = 23.3
    
    print("\n" + "-" * 80)
    print(f"{'Metric':<30} {'Prompted':<15} {'Zero-Shot':<15} {'Difference':<15}")
    print("-" * 80)
    print(f"{'Execution Accuracy (EX)':<30} {prompted_ex:>6.1f}%       {zero_shot_ex:>6.1f}%       {zero_shot_ex - prompted_ex:>+6.1f} p.p.")
    print(f"{'Exact Match (EM)':<30} {prompted_em:>6.1f}%       {zero_shot_em:>6.1f}%       {zero_shot_em - prompted_em:>+6.1f} p.p.")
    
    # Analysis
    print("\n" + "-" * 80)
    print("ANALYSIS:")
    print("-" * 80)
    
    if zero_shot_ex > prompted_ex:
        print("  ⚠️ Zero-shot performed BETTER than prompted on EX")
        print("    → Your prompt may need improvement for this domain")
    elif zero_shot_ex < prompted_ex:
        print("  ✓ Prompted performed BETTER than zero-shot on EX")
        improvement = prompted_ex - zero_shot_ex
        print(f"    → Your prompt improved accuracy by {improvement:.1f} percentage points")
    else:
        print("  → No significant difference in EX")
    
    if zero_shot_em > prompted_em:
        print("  ⚠️ Zero-shot performed BETTER than prompted on EM")
    elif zero_shot_em < prompted_em:
        print("  ✓ Prompted performed BETTER than zero-shot on EM")
        improvement = prompted_em - zero_shot_em
        print(f"    → Your prompt improved exact match by {improvement:.1f} percentage points")
    
    # Final table for thesis
    print("\n" + "=" * 80)
    print("FINAL RESULTS TABLE FOR THESIS".center(80))
    print("=" * 80)
    print("\n")
    print(f"{'Domain':<20} {'Prompted EX':<15} {'Zero-shot EX':<15} {'Δ EX':<12} {'Prompted EM':<15} {'Zero-shot EM':<15}")
    print("-" * 95)
    print(f"{'RideShare':<20} {prompted_ex:>6.1f}%       {zero_shot_ex:>6.1f}%       {zero_shot_ex - prompted_ex:>+6.1f}       {prompted_em:>6.1f}%       {zero_shot_em:>6.1f}%")
    print("\n" + "=" * 80)

# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    # Check if database exists
    if not os.path.exists(DB_FILE):
        print(f"ERROR: Database file '{DB_FILE}' not found!")
        print("Please ensure the database exists before running evaluation.")
        exit(1)
    
    # Check API key
    if not os.getenv("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY not found in .env file!")
        print("Please create a .env file with your API key.")
        exit(1)
    
    # Run zero-shot evaluation
    results, ex_pass, em_pass, stats = run_zero_shot_evaluation()
    
    # Compare with prompted results
    compare_with_prompted(ex_pass/len(TEST_QUESTIONS)*100, em_pass/len(TEST_QUESTIONS)*100)
    
    print("\n✓ Zero-shot evaluation complete for RideShare!")
    print("  Files generated:")
    print("    - zero_shot_rideshare_results_[timestamp].csv")
    print("    - zero_shot_rideshare_summary_[timestamp].txt")