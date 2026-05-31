"""
asset_evaluation.py
===================
Evaluation framework for NL2SQL queries on asset management database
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
DB_FILE = "assets.db"

# ============================================================================
# DATABASE SCHEMA
# ============================================================================
SCHEMA = """
Database: SQLite with Asset Management tables

Table: assets
  - asset_id          INTEGER PRIMARY KEY
  - asset_name        TEXT
  - category          TEXT (Laptop, Printer, Projector, Server, Network, HVAC, Vehicle, Furniture, Monitor, Phone)
  - purchase_date     TEXT (YYYY-MM-DD)
  - purchase_cost     REAL
  - location          TEXT
  - condition         TEXT (Good, Fair, Poor)
  - warranty_expiry   TEXT (YYYY-MM-DD)
  - status            TEXT (Active, Needs Repair, Decommissioned, Under Maintenance)
  - depreciation_rate REAL
  - current_value     REAL
  - last_maintenance  TEXT (YYYY-MM-DD or NULL)
  - risk_level        TEXT (High, Medium, Low)

Table: maintenance
  - maintenance_id    INTEGER PRIMARY KEY
  - asset_id          INTEGER FOREIGN KEY → assets.asset_id
  - maintenance_date  TEXT (YYYY-MM-DD)
  - maintenance_type  TEXT
  - cost              REAL
  - technician        TEXT
  - notes             TEXT
"""

# ============================================================================
# SYSTEM PROMPT
# ============================================================================
SYSTEM_PROMPT = f"""
You are an expert SQL assistant for Asset Management.
Convert natural language questions into valid SQLite SQL queries.

{SCHEMA}

RULES:
1. Use LOWER() for text comparisons
2. Date boundaries: "after 2022" → > '2022-12-31', "before 2020" → < '2020-01-01'
3. NULL handling: "no maintenance" → last_maintenance IS NULL
4. For joins, prefix columns with a. or m. (e.g., a.asset_id, m.cost)
5. Return ONLY JSON: {{"sql": "...", "explanation": "..."}}

EXAMPLES:

Q: Show all laptops
A: {{"sql": "SELECT asset_id, asset_name, category, location, condition, status FROM assets WHERE LOWER(category) = 'laptop'", "explanation": "Lists all laptop assets"}}

Q: How many servers?
A: {{"sql": "SELECT COUNT(*) AS total_servers FROM assets WHERE LOWER(category) = 'server'", "explanation": "Counts server assets"}}

Q: Assets purchased after 2021
A: {{"sql": "SELECT asset_id, asset_name, category, purchase_date FROM assets WHERE purchase_date > '2021-12-31'", "explanation": "Assets bought in 2022 or later"}}

Q: Assets with no maintenance
A: {{"sql": "SELECT asset_id, asset_name, category FROM assets WHERE last_maintenance IS NULL", "explanation": "Never maintained assets"}}
"""

# ============================================================================
# TEST QUESTIONS (30 questions covering Simple, Medium, Complex)
# ============================================================================
TEST_QUESTIONS = [
    # SIMPLE (1 table, 1 condition)
    {
        "id": 1,
        "level": "Simple",
        "question": "Show me all the laptops we have",
        "gold_sql": "SELECT asset_id, asset_name, category, location, condition, status FROM assets WHERE LOWER(category) = 'laptop'"
    },
    {
        "id": 2,
        "level": "Simple",
        "question": "Which assets are currently under maintenance?",
        "gold_sql": "SELECT asset_id, asset_name, category, location FROM assets WHERE LOWER(status) = 'under maintenance'"
    },
    {
        "id": 3,
        "level": "Simple",
        "question": "List all assets in poor condition",
        "gold_sql": "SELECT asset_id, asset_name, category, location, status FROM assets WHERE LOWER(condition) = 'poor'"
    },
    {
        "id": 4,
        "level": "Simple",
        "question": "How many active assets do we have?",
        "gold_sql": "SELECT COUNT(*) AS total_active FROM assets WHERE LOWER(status) = 'active'"
    },
    {
        "id": 5,
        "level": "Simple",
        "question": "Show me all high risk assets",
        "gold_sql": "SELECT asset_id, asset_name, category, location, condition, status FROM assets WHERE LOWER(risk_level) = 'high'"
    },
    {
        "id": 6,
        "level": "Simple",
        "question": "Which assets were purchased after 2022?",
        "gold_sql": "SELECT asset_id, asset_name, category, purchase_date, purchase_cost FROM assets WHERE purchase_date > '2022-12-31'"
    },
    {
        "id": 7,
        "level": "Simple",
        "question": "List all decommissioned assets",
        "gold_sql": "SELECT asset_id, asset_name, category, location FROM assets WHERE LOWER(status) = 'decommissioned'"
    },
    {
        "id": 8,
        "level": "Simple",
        "question": "Show the 5 most expensive assets",
        "gold_sql": "SELECT asset_id, asset_name, category, purchase_cost FROM assets ORDER BY purchase_cost DESC LIMIT 5"
    },
    {
        "id": 9,
        "level": "Simple",
        "question": "Which assets have no maintenance record?",
        "gold_sql": "SELECT asset_id, asset_name, category, location FROM assets WHERE last_maintenance IS NULL"
    },
    {
        "id": 10,
        "level": "Simple",
        "question": "Show all servers",
        "gold_sql": "SELECT asset_id, asset_name, category, location, condition FROM assets WHERE LOWER(category) = 'server'"
    },
    
    # MEDIUM (2+ conditions or joins)
    {
        "id": 11,
        "level": "Medium",
        "question": "Show laptops that are in good condition and currently active",
        "gold_sql": "SELECT asset_id, asset_name, category, location, condition, status FROM assets WHERE LOWER(category) = 'laptop' AND LOWER(condition) = 'good' AND LOWER(status) = 'active'"
    },
    {
        "id": 12,
        "level": "Medium",
        "question": "Which assets have an expired warranty?",
        "gold_sql": "SELECT asset_id, asset_name, category, warranty_expiry, condition FROM assets WHERE warranty_expiry < date('now')"
    },
    {
        "id": 13,
        "level": "Medium",
        "question": "Show high risk assets that need repair",
        "gold_sql": "SELECT asset_id, asset_name, category, location, condition FROM assets WHERE LOWER(risk_level) = 'high' AND LOWER(status) = 'needs repair'"
    },
    {
        "id": 14,
        "level": "Medium",
        "question": "How many assets are in each category?",
        "gold_sql": "SELECT category, COUNT(*) as total FROM assets GROUP BY category ORDER BY total DESC"
    },
    {
        "id": 15,
        "level": "Medium",
        "question": "What is the average purchase cost by category?",
        "gold_sql": "SELECT category, ROUND(AVG(purchase_cost), 2) as avg_cost FROM assets GROUP BY category ORDER BY avg_cost DESC"
    },
    {
        "id": 16,
        "level": "Medium",
        "question": "Show servers that are either high risk or in poor condition",
        "gold_sql": "SELECT asset_id, asset_name, category, condition, risk_level FROM assets WHERE LOWER(category) = 'server' AND (LOWER(risk_level) = 'high' OR LOWER(condition) = 'poor')"
    },
    {
        "id": 17,
        "level": "Medium",
        "question": "List assets with their maintenance count",
        "gold_sql": "SELECT a.asset_id, a.asset_name, a.category, COUNT(m.maintenance_id) as maintenance_count FROM assets a LEFT JOIN maintenance m ON a.asset_id = m.asset_id GROUP BY a.asset_id ORDER BY maintenance_count DESC"
    },
    {
        "id": 18,
        "level": "Medium",
        "question": "Show assets purchased before 2020 that are still active",
        "gold_sql": "SELECT asset_id, asset_name, category, purchase_date, status FROM assets WHERE purchase_date < '2020-01-01' AND LOWER(status) = 'active'"
    },
    {
        "id": 19,
        "level": "Medium",
        "question": "Which assets are under warranty and in good condition?",
        "gold_sql": "SELECT asset_id, asset_name, category, warranty_expiry, condition FROM assets WHERE warranty_expiry >= date('now') AND LOWER(condition) = 'good'"
    },
    {
        "id": 20,
        "level": "Medium",
        "question": "What is the total maintenance cost for each asset?",
        "gold_sql": "SELECT a.asset_id, a.asset_name, a.category, ROUND(SUM(m.cost), 2) as total_cost FROM assets a LEFT JOIN maintenance m ON a.asset_id = m.asset_id GROUP BY a.asset_id ORDER BY total_cost DESC"
    },
    
    # COMPLEX (multiple joins, dates, subqueries)
    {
        "id": 21,
        "level": "Complex",
        "question": "Show high risk assets with expired warranties that have never been maintained",
        "gold_sql": "SELECT asset_id, asset_name, category, location, warranty_expiry FROM assets WHERE LOWER(risk_level) = 'high' AND warranty_expiry < date('now') AND last_maintenance IS NULL"
    },
    {
        "id": 22,
        "level": "Complex",
        "question": "Which assets haven't had maintenance in the last year?",
        "gold_sql": "SELECT asset_id, asset_name, category, last_maintenance FROM assets WHERE last_maintenance < date('now', '-365 days') OR last_maintenance IS NULL"
    },
    {
        "id": 23,
        "level": "Complex",
        "question": "Show maintenance history for all high risk assets",
        "gold_sql": "SELECT a.asset_name, a.category, a.risk_level, m.maintenance_date, m.maintenance_type, m.cost, m.technician FROM assets a JOIN maintenance m ON a.asset_id = m.asset_id WHERE LOWER(a.risk_level) = 'high' ORDER BY m.maintenance_date DESC"
    },
    {
        "id": 24,
        "level": "Complex",
        "question": "What is the average current value by risk level?",
        "gold_sql": "SELECT risk_level, COUNT(*) as count, ROUND(AVG(current_value), 2) as avg_value FROM assets GROUP BY risk_level"
    },
    {
        "id": 25,
        "level": "Complex",
        "question": "Show assets in poor condition or with expired warranty, ordered by purchase date",
        "gold_sql": "SELECT asset_id, asset_name, category, condition, warranty_expiry, purchase_date FROM assets WHERE LOWER(condition) = 'poor' OR warranty_expiry < date('now') ORDER BY purchase_date"
    },
    {
        "id": 26,
        "level": "Complex",
        "question": "Which categories have the highest average maintenance cost?",
        "gold_sql": "SELECT a.category, ROUND(AVG(m.cost), 2) as avg_cost FROM assets a JOIN maintenance m ON a.asset_id = m.asset_id GROUP BY a.category ORDER BY avg_cost DESC"
    },
    {
        "id": 27,
        "level": "Complex",
        "question": "Show assets with more than 3 maintenance events",
        "gold_sql": "SELECT a.asset_id, a.asset_name, a.category, COUNT(m.maintenance_id) as maint_count FROM assets a JOIN maintenance m ON a.asset_id = m.asset_id GROUP BY a.asset_id HAVING COUNT(m.maintenance_id) > 3 ORDER BY maint_count DESC"
    },
    {
        "id": 28,
        "level": "Complex",
        "question": "List high risk assets purchased more than 4 years ago with their total maintenance spending",
        "gold_sql": "SELECT a.asset_id, a.asset_name, a.purchase_date, ROUND(SUM(m.cost), 2) as total_spent FROM assets a LEFT JOIN maintenance m ON a.asset_id = m.asset_id WHERE LOWER(a.risk_level) = 'high' AND a.purchase_date < date('now', '-4 years') GROUP BY a.asset_id"
    },
    {
        "id": 29,
        "level": "Complex",
        "question": "Show the most recent maintenance for each asset category",
        "gold_sql": "SELECT a.category, MAX(m.maintenance_date) as latest_maintenance FROM assets a LEFT JOIN maintenance m ON a.asset_id = m.asset_id GROUP BY a.category"
    },
    {
        "id": 30,
        "level": "Complex",
        "question": "Which assets have lost more than 70% of their original value?",
        "gold_sql": "SELECT asset_id, asset_name, category, purchase_cost, current_value, ROUND((1 - current_value/purchase_cost)*100, 1) as depreciation_pct FROM assets WHERE current_value < purchase_cost * 0.30"
    }
]

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def generate_sql(question, retries=2):
    """Generate SQL from natural language question using GPT"""
    for attempt in range(retries):
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": question}
                ],
                temperature=0
            )
            raw = response.choices[0].message.content.strip()
            
            # Remove markdown code blocks if present
            raw = re.sub(r'^```json\n?', '', raw)
            raw = re.sub(r'^```\n?', '', raw)
            raw = re.sub(r'\n?```$', '', raw)
            
            data = json.loads(raw)
            return data.get("sql", "").strip()
        except Exception as e:
            if attempt == retries - 1:
                return f"ERROR: {str(e)}"
    return "ERROR: Max retries exceeded"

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
    
    # Check if first column (usually asset_id) matches
    if not gold_df.empty and not gen_df.empty:
        gold_ids = set(gold_df.iloc[:, 0])
        gen_ids = set(gen_df.iloc[:, 0])
        if gold_ids == gen_ids:
            return True, "keys_match"
    
    return False, "no_match"

def normalize_sql(sql):
    """Normalize SQL for exact string comparison"""
    sql = sql.lower().strip()
    sql = re.sub(r'\s+', ' ', sql)
    sql = sql.rstrip(';')
    return sql

def print_detailed_summary(results, ex_pass, em_pass, stats, start_time):
    """Print comprehensive evaluation summary with numbers"""
    
    total = len(TEST_QUESTIONS)
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()
    
    print("\n" + "=" * 80)
    print("EVALUATION SUMMARY REPORT".center(80))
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
    
    # Performance by Question ID
    print("\n[4] DETAILED RESULTS BY QUESTION")
    print("-" * 80)
    print(f"{'ID':<4} {'Level':<8} {'EX':<6} {'EM':<6} {'Match Type':<15} {'Question'}")
    print("-" * 80)
    
    for r in results:
        print(f"{r['ID']:<4} {r['Level']:<8} {r['EX']:<6} {r['EM']:<6} {r['Match_Type']:<15} {r['Question'][:50]}")
    
    # Failed Questions Analysis
    failed_ex = [r for r in results if r['EX'] == 'FAIL']
    failed_em = [r for r in results if r['EM'] == 'FAIL']
    
    if failed_ex:
        print("\n[5] FAILED EXECUTION ACCURACY (EX) ANALYSIS")
        print("-" * 80)
        print(f"  Total Failed: {len(failed_ex)}/{total}")
        print(f"  Failed by Level:")
        for level in ['Simple', 'Medium', 'Complex']:
            level_fails = [r for r in failed_ex if r['Level'] == level]
            if level_fails:
                print(f"    - {level}: {len(level_fails)}/{stats[level]['total']} ({len(level_fails)/stats[level]['total']*100:.1f}%)")
    
    if failed_em:
        print("\n[6] FAILED EXACT MATCH (EM) ANALYSIS")
        print("-" * 80)
        print(f"  Total Failed: {len(failed_em)}/{total}")
        print(f"  Failed by Level:")
        for level in ['Simple', 'Medium', 'Complex']:
            level_fails = [r for r in failed_em if r['Level'] == level]
            if level_fails:
                print(f"    - {level}: {len(level_fails)}/{stats[level]['total']} ({len(level_fails)/stats[level]['total']*100:.1f}%)")
    
    # Performance Score
    print("\n[7] OVERALL PERFORMANCE SCORE")
    print("-" * 80)
    
    # Weighted score (70% EX, 30% EM)
    ex_score = (ex_pass/total) * 70
    em_score = (em_pass/total) * 30
    total_score = ex_score + em_score
    
    print(f"  Execution Accuracy Score (70% weight):  {ex_score:.1f}/70")
    print(f"  Exact Match Score (30% weight):         {em_score:.1f}/30")
    print(f"  TOTAL SCORE:                             {total_score:.1f}/100")
    
    # Grade
    if total_score >= 90:
        grade = "A - Excellent"
    elif total_score >= 80:
        grade = "B - Good"
    elif total_score >= 70:
        grade = "C - Satisfactory"
    elif total_score >= 60:
        grade = "D - Below Average"
    else:
        grade = "F - Poor"
    
    print(f"  Grade:                                   {grade}")
    
    # Recommendations
    print("\n[8] RECOMMENDATIONS")
    print("-" * 80)
    
    if ex_pass/total < 0.7:
        print("  - Execution accuracy is low (<70%). Consider:")
        print("    * Improving system prompt with more examples")
        print("    * Adding more specific column selection rules")
        print("    * Reviewing failed queries for patterns")
    
    if em_pass/total < 0.5:
        print("  - Exact match is low (<50%). Consider:")
        print("    * Standardizing SQL formatting rules")
        print("    * Using SQL parsing and reformatting")
    
    if len(failed_ex) > 0:
        print(f"  - Focus on improving the {len(failed_ex)} failed EX queries")
        print("  - Common error patterns to address:")
        error_patterns = {}
        for r in failed_ex:
            if 'Error' in r and r['Error']:
                error_type = r['Error'][:50]
                error_patterns[error_type] = error_patterns.get(error_type, 0) + 1
        
        for error, count in list(error_patterns.items())[:3]:
            print(f"    * {error}: {count} occurrences")
    
    print("\n" + "=" * 80)
    print("END OF EVALUATION REPORT".center(80))
    print("=" * 80)

# ============================================================================
# MAIN EVALUATION FUNCTION
# ============================================================================

def run_evaluation():
    """Run the complete evaluation"""
    start_time = datetime.now()
    
    print("=" * 80)
    print("ASSET MANAGEMENT NL2SQL EVALUATION".center(80))
    print("=" * 80)
    print(f"\nStart Time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Database: {DB_FILE}")
    print(f"Total Questions: {len(TEST_QUESTIONS)}")
    print("\n" + "-" * 80)
    print("RUNNING TESTS...")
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
        
        # Generate SQL
        gen_sql = generate_sql(test['question'])
        
        if gen_sql.startswith("ERROR"):
            print(f"      [FAIL] Generation failed: {gen_sql}\n")
            results.append({
                'ID': test['id'],
                'Level': test['level'],
                'Question': test['question'],
                'Gold_SQL': test['gold_sql'],
                'Generated_SQL': gen_sql,
                'EX': 'FAIL',
                'EM': 'FAIL',
                'Match_Type': 'error',
                'Error': gen_sql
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
     
            'Gold_SQL': test['gold_sql'],
                   'Generated_SQL': gen_sql,
            'EX': ex_result,
            'EM': em_result,
            'Match_Type': match_type,
            'Error': gen_err if gen_err else ''
        })
    
    # Print detailed summary
    print_detailed_summary(results, ex_pass, em_pass, stats, start_time)
    
    # Save detailed results to CSV
    df_results = pd.DataFrame(results)
    csv_filename = f"evaluation_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    df_results.to_csv(csv_filename, index=False)
    print(f"\nDetailed results saved to: {csv_filename}")
    
    # Save summary report to text file
    txt_filename = f"evaluation_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    with open(txt_filename, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("ASSET MANAGEMENT NL2SQL EVALUATION REPORT\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total Questions: {len(TEST_QUESTIONS)}\n")
        f.write(f"Execution Accuracy: {ex_pass}/{len(TEST_QUESTIONS)} = {ex_pass/len(TEST_QUESTIONS)*100:.1f}%\n")
        f.write(f"Exact Match: {em_pass}/{len(TEST_QUESTIONS)} = {em_pass/len(TEST_QUESTIONS)*100:.1f}%\n\n")
        
        f.write("Breakdown by Level:\n")
        for level in ['Simple', 'Medium', 'Complex']:
            s = stats[level]
            if s['total'] > 0:
                f.write(f"  {level}: EX={s['ex']}/{s['total']} ({s['ex']/s['total']*100:.1f}%), ")
                f.write(f"EM={s['em']}/{s['total']} ({s['em']/s['total']*100:.1f}%)\n")
        
        f.write("\nFailed Queries:\n")
        for r in results:
            if r['EX'] == 'FAIL':
                f.write(f"\nQ{r['ID']} [{r['Level']}]: {r['Question']}\n")
                f.write(f"  Gold: {r['Gold_SQL'][:200]}\n")
                f.write(f"  Generated: {r['Generated_SQL'][:200]}\n")
    
    print(f"Summary report saved to: {txt_filename}")
    
    return results, ex_pass, em_pass, stats

# ============================================================================
# RUN EVALUATION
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
    
    # Run evaluation
    run_evaluation()