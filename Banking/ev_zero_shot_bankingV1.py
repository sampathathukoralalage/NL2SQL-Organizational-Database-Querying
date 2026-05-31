"""
zero_shot_evaluation_banking.py
================================
Zero-shot evaluation for Banking database - NO system prompt, NO examples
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
DB_FILE = "bank_sqlite.db"

# ============================================================================
# TEST QUESTIONS (30 questions covering Simple, Medium, Complex)
# ============================================================================
TEST_QUESTIONS = [
    # SIMPLE (Basic single-table or simple condition)
    {
        "id": 1,
        "level": "Simple",
        "question": "Show all customers",
        "gold_sql": "SELECT c.customer_id, c.first_name, c.last_name, c.email, c.city, c.credit_score, c.created_at FROM customers c"
    },
    {
        "id": 2,
        "level": "Simple",
        "question": "How many customers are there?",
        "gold_sql": "SELECT COUNT(*) AS total_customers FROM customers"
    },
    {
        "id": 3,
        "level": "Simple",
        "question": "Show all accounts",
        "gold_sql": "SELECT a.account_id, a.customer_id, a.account_type, a.balance_usd, a.open_date FROM accounts a"
    },
    {
        "id": 4,
        "level": "Simple",
        "question": "How many accounts are there?",
        "gold_sql": "SELECT COUNT(*) AS total_accounts FROM accounts"
    },
    {
        "id": 5,
        "level": "Simple",
        "question": "Show all cards",
        "gold_sql": "SELECT cd.card_id, cd.account_id, cd.card_type, cd.expiration_date FROM cards cd"
    },
    {
        "id": 6,
        "level": "Simple",
        "question": "Show all merchants",
        "gold_sql": "SELECT m.merchant_id, m.merchant_name, m.city FROM merchants m"
    },
    {
        "id": 7,
        "level": "Simple",
        "question": "Show all branches",
        "gold_sql": "SELECT b.branch_id, b.branch_name, b.manager_name, b.city, b.country FROM branches b"
    },
    {
        "id": 8,
        "level": "Simple",
        "question": "Show all loans",
        "gold_sql": "SELECT l.loan_id, l.customer_id, l.loan_amount, l.interest_rate, l.start_date FROM loans l"
    },
    {
        "id": 9,
        "level": "Simple",
        "question": "Show all transactions",
        "gold_sql": "SELECT t.transaction_id, t.account_id, t.merchant_id, t.amount_usd, t.transaction_date FROM transactions t"
    },
    {
        "id": 10,
        "level": "Simple",
        "question": "Show customers with credit score above 750",
        "gold_sql": "SELECT c.customer_id, c.first_name, c.last_name, c.email, c.city, c.credit_score, c.created_at FROM customers c WHERE c.credit_score > 750"
    },
    
    # MEDIUM (2+ conditions or joins)
    {
        "id": 11,
        "level": "Medium",
        "question": "Show customers with low credit score below 600",
        "gold_sql": "SELECT c.customer_id, c.first_name, c.last_name, c.email, c.city, c.credit_score FROM customers c WHERE c.credit_score < 600"
    },
    {
        "id": 12,
        "level": "Medium",
        "question": "Show highest balance accounts",
        "gold_sql": "SELECT a.account_id, a.customer_id, a.account_type, a.balance_usd, a.open_date FROM accounts a ORDER BY a.balance_usd DESC"
    },
    {
        "id": 13,
        "level": "Medium",
        "question": "What is the total balance by account type?",
        "gold_sql": "SELECT a.account_type, ROUND(SUM(a.balance_usd), 2) AS total_balance FROM accounts a GROUP BY a.account_type ORDER BY total_balance DESC"
    },
    {
        "id": 14,
        "level": "Medium",
        "question": "Show expired cards",
        "gold_sql": "SELECT cd.card_id, cd.account_id, cd.card_type, cd.expiration_date FROM cards cd WHERE cd.expiration_date < date('now')"
    },
    {
        "id": 15,
        "level": "Medium",
        "question": "Show valid credit cards (not expired)",
        "gold_sql": "SELECT cd.card_id, cd.account_id, cd.card_type, cd.expiration_date FROM cards cd WHERE cd.expiration_date >= date('now')"
    },
    {
        "id": 16,
        "level": "Medium",
        "question": "Show the largest transactions with merchant names",
        "gold_sql": "SELECT t.transaction_id, t.account_id, m.merchant_name, m.city, t.amount_usd, t.transaction_date FROM transactions t JOIN merchants m ON t.merchant_id = m.merchant_id ORDER BY t.amount_usd DESC"
    },
    {
        "id": 17,
        "level": "Medium",
        "question": "Which customers have the largest loans?",
        "gold_sql": "SELECT c.customer_id, c.first_name, c.last_name, c.city, l.loan_id, l.loan_amount, l.interest_rate, l.start_date FROM loans l JOIN customers c ON l.customer_id = c.customer_id ORDER BY l.loan_amount DESC"
    },
    {
        "id": 18,
        "level": "Medium",
        "question": "What is the average loan amount?",
        "gold_sql": "SELECT ROUND(AVG(l.loan_amount), 2) AS avg_loan_amount FROM loans l"
    },
    {
        "id": 19,
        "level": "Medium",
        "question": "Show customers who have accounts with balance above $10,000",
        "gold_sql": "SELECT DISTINCT c.customer_id, c.first_name, c.last_name, c.city, a.balance_usd FROM customers c JOIN accounts a ON c.customer_id = a.customer_id WHERE a.balance_usd > 10000 ORDER BY a.balance_usd DESC"
    },
    {
        "id": 20,
        "level": "Medium",
        "question": "What is the average transaction amount by merchant?",
        "gold_sql": "SELECT m.merchant_name, ROUND(AVG(t.amount_usd), 2) AS avg_transaction_amount, COUNT(t.transaction_id) AS transaction_count FROM transactions t JOIN merchants m ON t.merchant_id = m.merchant_id GROUP BY m.merchant_name ORDER BY avg_transaction_amount DESC"
    },
    
    # COMPLEX (multiple joins, aggregations, subqueries)
    {
        "id": 21,
        "level": "Complex",
        "question": "Show total spending by customer",
        "gold_sql": "SELECT c.customer_id, c.first_name, c.last_name, c.city, ROUND(SUM(t.amount_usd), 2) AS total_spending, COUNT(t.transaction_id) AS transaction_count FROM customers c JOIN accounts a ON c.customer_id = a.customer_id JOIN transactions t ON a.account_id = t.account_id GROUP BY c.customer_id ORDER BY total_spending DESC"
    },
    {
        "id": 22,
        "level": "Complex",
        "question": "Show total spending by merchant",
        "gold_sql": "SELECT m.merchant_id, m.merchant_name, m.city, ROUND(SUM(t.amount_usd), 2) AS total_spending, COUNT(t.transaction_id) AS transaction_count FROM merchants m JOIN transactions t ON m.merchant_id = t.merchant_id GROUP BY m.merchant_name ORDER BY total_spending DESC"
    },
    {
        "id": 23,
        "level": "Complex",
        "question": "Which city has the most customers?",
        "gold_sql": "SELECT c.city, COUNT(c.customer_id) AS customer_count FROM customers c GROUP BY c.city ORDER BY customer_count DESC LIMIT 5"
    },
    {
        "id": 24,
        "level": "Complex",
        "question": "Show branches in each country with branch counts",
        "gold_sql": "SELECT b.country, COUNT(b.branch_id) AS branch_count FROM branches b GROUP BY b.country ORDER BY branch_count DESC"
    },
    {
        "id": 25,
        "level": "Complex",
        "question": "Show customers with no transactions",
        "gold_sql": "SELECT c.customer_id, c.first_name, c.last_name, c.city FROM customers c LEFT JOIN accounts a ON c.customer_id = a.customer_id LEFT JOIN transactions t ON a.account_id = t.account_id WHERE t.transaction_id IS NULL GROUP BY c.customer_id"
    },
    {
        "id": 26,
        "level": "Complex",
        "question": "What is the total balance by city?",
        "gold_sql": "SELECT c.city, ROUND(SUM(a.balance_usd), 2) AS total_balance, COUNT(a.account_id) AS account_count FROM customers c JOIN accounts a ON c.customer_id = a.customer_id GROUP BY c.city ORDER BY total_balance DESC"
    },
    {
        "id": 27,
        "level": "Complex",
        "question": "Show customers with multiple accounts",
        "gold_sql": "SELECT c.customer_id, c.first_name, c.last_name, c.city, COUNT(a.account_id) AS account_count FROM customers c JOIN accounts a ON c.customer_id = a.customer_id GROUP BY c.customer_id HAVING COUNT(a.account_id) > 1 ORDER BY account_count DESC"
    },
    {
        "id": 28,
        "level": "Complex",
        "question": "What is the average credit score by city?",
        "gold_sql": "SELECT c.city, ROUND(AVG(c.credit_score), 2) AS avg_credit_score, COUNT(c.customer_id) AS customer_count FROM customers c GROUP BY c.city ORDER BY avg_credit_score DESC"
    },
    {
        "id": 29,
        "level": "Complex",
        "question": "Show monthly transaction volume for the last 6 months",
        "gold_sql": "SELECT strftime('%Y-%m', t.transaction_date) AS month, ROUND(SUM(t.amount_usd), 2) AS total_volume, COUNT(t.transaction_id) AS transaction_count FROM transactions t WHERE t.transaction_date >= datetime('now', '-6 months') GROUP BY strftime('%Y-%m', t.transaction_date) ORDER BY month DESC"
    },
    {
        "id": 30,
        "level": "Complex",
        "question": "Show customers with high credit score and high account balances (both > 700 credit score and > $50,000 balance)",
        "gold_sql": "SELECT c.customer_id, c.first_name, c.last_name, c.city, c.credit_score, ROUND(SUM(a.balance_usd), 2) AS total_balance FROM customers c JOIN accounts a ON c.customer_id = a.customer_id WHERE c.credit_score > 700 GROUP BY c.customer_id HAVING SUM(a.balance_usd) > 50000 ORDER BY total_balance DESC"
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
    
    # Check if first column matches (customer_id or account_id set)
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
    print("ZERO-SHOT NL2SQL EVALUATION - BANKING DATABASE".center(80))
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
    print("ZERO-SHOT EVALUATION SUMMARY - BANKING".center(80))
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
    csv_filename = f"zero_shot_banking_results_{timestamp}.csv"
    df_results.to_csv(csv_filename, index=False)
    print(f"\nDetailed results saved to: {csv_filename}")
    
    # Save summary report
    txt_filename = f"zero_shot_banking_summary_{timestamp}.txt"
    with open(txt_filename, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("ZERO-SHOT NL2SQL EVALUATION REPORT - BANKING\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Configuration: NO system prompt, NO examples, NO rules\n")
        f.write(f"Database: bank_sqlite.db\n")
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
    print("COMPARISON: PROMPTED vs ZERO-SHOT - BANKING".center(80))
    print("=" * 80)
    
    # These are your prompted results from banking_evaluation_results CSV
    # From your file: banking_evaluation_results_20260522_022801.csv
    # EX = 25/30 = 83.3%, EM = 15/30 = 50.0%
    prompted_ex = 83.3
    prompted_em = 50.0
    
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
    print(f"{'Banking':<20} {prompted_ex:>6.1f}%       {zero_shot_ex:>6.1f}%       {zero_shot_ex - prompted_ex:>+6.1f}       {prompted_em:>6.1f}%       {zero_shot_em:>6.1f}%")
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
    
    print("\n✓ Zero-shot evaluation complete for Banking!")
    print("  Files generated:")
    print("    - zero_shot_banking_results_[timestamp].csv")
    print("    - zero_shot_banking_summary_[timestamp].txt")