"""
banking_evaluation.py
=====================
Evaluation framework for NL2SQL queries on Banking database system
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
# DATABASE SCHEMA
# ============================================================================
SCHEMA = """
Database: SQLite with Banking Management tables

Table: customers
  customer_id   VARCHAR(20) primary key
  first_name    VARCHAR(50)
  last_name     VARCHAR(50)
  email         VARCHAR(100)
  city          VARCHAR(50)
  credit_score  INT
  created_at    DATETIME

Table: accounts
  account_id    VARCHAR(20) primary key
  customer_id   VARCHAR(20) foreign key → customers.customer_id
  account_type  VARCHAR(20)
  balance_usd   DECIMAL(12,2)
  open_date     DATETIME

Table: cards
  card_id          VARCHAR(20) primary key
  account_id       VARCHAR(20) foreign key → accounts.account_id
  card_type        VARCHAR(20)
  expiration_date  DATETIME

Table: merchants
  merchant_id    VARCHAR(20) primary key
  merchant_name  VARCHAR(100)
  city           VARCHAR(50)

Table: branches
  branch_id     VARCHAR(20) primary key
  branch_name   VARCHAR(100)
  manager_name  VARCHAR(100)
  city          VARCHAR(50)
  country       VARCHAR(50)

Table: loans
  loan_id        VARCHAR(20) primary key
  customer_id    VARCHAR(20) foreign key → customers.customer_id
  loan_amount    DECIMAL(12,2)
  interest_rate  DECIMAL(5,2)
  start_date     DATETIME

Table: transactions
  transaction_id    VARCHAR(25) primary key
  account_id        VARCHAR(20) foreign key → accounts.account_id
  merchant_id       VARCHAR(20) foreign key → merchants.merchant_id
  amount_usd        DECIMAL(12,2)
  transaction_date  DATETIME
"""

# ============================================================================
# SYSTEM PROMPT (matching app.py)
# ============================================================================
SYSTEM_PROMPT = f"""
You are an expert SQL assistant for a Banking database system.
Convert natural language questions into valid SQLite SELECT queries.

{SCHEMA}

GENERAL RULES:
1. Generate ONLY SQLite SELECT queries.
2. Never generate INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, PRAGMA.
3. Use only the tables and columns defined in the schema.
4. Always use table aliases for joins.
5. For text comparisons, use LOWER(column) = 'lowercase_value'.
6. Return ONLY raw JSON. No markdown. No backticks.

Output format:
{{"sql": "...", "explanation": "...", "columns_used": ["col1", "col2"]}}

DEFAULT COLUMN SELECTION RULES:
1. Listing customers: SELECT c.customer_id, c.first_name, c.last_name, c.email, c.city, c.credit_score, c.created_at FROM customers c
2. Listing accounts: SELECT a.account_id, a.customer_id, a.account_type, a.balance_usd, a.open_date FROM accounts a
3. Listing cards: SELECT cd.card_id, cd.account_id, cd.card_type, cd.expiration_date FROM cards cd
4. Listing merchants: SELECT m.merchant_id, m.merchant_name, m.city FROM merchants m
5. Listing branches: SELECT b.branch_id, b.branch_name, b.manager_name, b.city, b.country FROM branches b
6. Listing loans: SELECT l.loan_id, l.customer_id, l.loan_amount, l.interest_rate, l.start_date FROM loans l
7. Listing transactions: SELECT t.transaction_id, t.account_id, t.merchant_id, t.amount_usd, t.transaction_date FROM transactions t

JOIN RULES:
• Accounts with customer details: accounts a JOIN customers c ON a.customer_id = c.customer_id
• Cards with account details: cards cd JOIN accounts a ON cd.account_id = a.account_id
• Cards with customer details: cards cd JOIN accounts a ON cd.account_id = a.account_id JOIN customers c ON a.customer_id = c.customer_id
• Loans with customer details: loans l JOIN customers c ON l.customer_id = c.customer_id
• Transactions with merchant details: transactions t JOIN merchants m ON t.merchant_id = m.merchant_id
• Full transaction details: transactions t JOIN accounts a ON t.account_id = a.account_id JOIN customers c ON a.customer_id = c.customer_id JOIN merchants m ON t.merchant_id = m.merchant_id

COUNT RULES:
• how many customers → SELECT COUNT(*) AS total_customers FROM customers
• how many accounts → SELECT COUNT(*) AS total_accounts FROM accounts
• how many cards → SELECT COUNT(*) AS total_cards FROM cards
• how many merchants → SELECT COUNT(*) AS total_merchants FROM merchants
• how many branches → SELECT COUNT(*) AS total_branches FROM branches
• how many loans → SELECT COUNT(*) AS total_loans FROM loans
• how many transactions → SELECT COUNT(*) AS total_transactions FROM transactions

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
• expired cards → cd.expiration_date < date('now')
• active / valid cards → cd.expiration_date >= date('now')

AGGREGATION RULES:
• Total balance: ROUND(SUM(a.balance_usd), 2) AS total_balance
• Average balance: ROUND(AVG(a.balance_usd), 2) AS avg_balance
• Total transaction amount: ROUND(SUM(t.amount_usd), 2) AS total_transaction_amount
• Average transaction amount: ROUND(AVG(t.amount_usd), 2) AS avg_transaction_amount
• Total loan amount: ROUND(SUM(l.loan_amount), 2) AS total_loan_amount
• Average loan amount: ROUND(AVG(l.loan_amount), 2) AS avg_loan_amount
• Average credit score: ROUND(AVG(c.credit_score), 2) AS avg_credit_score
• GROUP BY queries must ORDER BY aggregate DESC

FEW-SHOT EXAMPLES:

Q: Show all customers
A: {{"sql": "SELECT c.customer_id, c.first_name, c.last_name, c.email, c.city, c.credit_score, c.created_at FROM customers c", "explanation": "Lists all customers.", "columns_used": []}}

Q: How many customers are there?
A: {{"sql": "SELECT COUNT(*) AS total_customers FROM customers", "explanation": "Counts all customers.", "columns_used": []}}

Q: Show customers with credit score above 750
A: {{"sql": "SELECT c.customer_id, c.first_name, c.last_name, c.email, c.city, c.credit_score, c.created_at FROM customers c WHERE c.credit_score > 750", "explanation": "Lists customers with credit scores above 750.", "columns_used": ["credit_score"]}}

Q: Show highest balance accounts
A: {{"sql": "SELECT a.account_id, a.customer_id, a.account_type, a.balance_usd, a.open_date FROM accounts a ORDER BY a.balance_usd DESC", "explanation": "Lists accounts ordered by highest balance first.", "columns_used": ["balance_usd"]}}
"""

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

def generate_sql(question, retries=2):
    """Generate SQL from natural language question using GPT (matching app.py)"""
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
    
    df = df.copy()
    for col in df.select_dtypes(include=['float64']).columns:
        df[col] = df[col].round(2)
    
    rows = [tuple(row) for row in df.values]
    return tuple(sorted(rows))

def compare_results(gold_df, gen_df):
    """Compare two result DataFrames"""
    gold_normalized = normalize_results(gold_df)
    gen_normalized = normalize_results(gen_df)
    
    if gold_normalized == gen_normalized:
        return True, "exact_match"
    
    # Check if first column matches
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

def print_detailed_summary(results, ex_pass, em_pass, stats, start_time):
    """Print comprehensive evaluation summary"""
    
    total = len(TEST_QUESTIONS)
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()
    
    print("\n" + "=" * 80)
    print("BANKING NL2SQL EVALUATION SUMMARY".center(80))
    print("=" * 80)
    
    print("\n[1] BASIC STATISTICS")
    print("-" * 80)
    print(f"  Total Questions Tested:     {total}")
    print(f"  Execution Time:              {duration:.2f} seconds")
    print(f"  Average Time per Question:   {duration/total:.2f} seconds")
    print(f"  Execution Accuracy (PASS):   {ex_pass}/{total} = {ex_pass/total*100:.1f}%")
    print(f"  Execution Accuracy (FAIL):   {total-ex_pass}/{total} = {(total-ex_pass)/total*100:.1f}%")
    print(f"  Exact Match (PASS):          {em_pass}/{total} = {em_pass/total*100:.1f}%")
    print(f"  Exact Match (FAIL):          {total-em_pass}/{total} = {(total-em_pass)/total*100:.1f}%")
    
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
    
    print("\n[3] MATCH TYPE DISTRIBUTION")
    print("-" * 80)
    match_types = {}
    for r in results:
        mt = r.get('Match_Type', 'unknown')
        match_types[mt] = match_types.get(mt, 0) + 1
    
    for match_type, count in match_types.items():
        percentage = (count/total)*100
        print(f"  {match_type:20s}: {count:3d}/{total:3d} ({percentage:5.1f}%)")
    
    print("\n[4] PERFORMANCE SCORE")
    print("-" * 80)
    ex_score = (ex_pass/total) * 70
    em_score = (em_pass/total) * 30
    total_score = ex_score + em_score
    
    print(f"  Execution Accuracy Score (70% weight):  {ex_score:.1f}/70")
    print(f"  Exact Match Score (30% weight):         {em_score:.1f}/30")
    print(f"  TOTAL SCORE:                             {total_score:.1f}/100")
    
    if total_score >= 90:
        grade = "A - Excellent"
    elif total_score >= 80:
        grade = "B - Good"
    elif total_score >= 70:
        grade = "C - Satisfactory"
    else:
        grade = "D - Needs Improvement"
    
    print(f"  Grade:                                   {grade}")
    
    # Failed Questions Analysis
    failed_ex = [r for r in results if r['EX'] == 'FAIL']
    if failed_ex:
        print("\n[5] FAILED QUERIES (First 5)")
        print("-" * 80)
        for f in failed_ex[:5]:
            print(f"\n  Q{f['ID']} [{f['Level']}]: {f['Question']}")
            print(f"    Generated: {f['Generated_SQL'][:100]}...")
            print(f"    Gold: {f['Gold_SQL'][:100]}...")
    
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
    print("BANKING NL2SQL EVALUATION".center(80))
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
    
    stats = {
        'Simple': {'total': 0, 'ex': 0, 'em': 0},
        'Medium': {'total': 0, 'ex': 0, 'em': 0},
        'Complex': {'total': 0, 'ex': 0, 'em': 0}
    }
    
    for idx, test in enumerate(TEST_QUESTIONS, 1):
        print(f"[{idx:02d}/{len(TEST_QUESTIONS)}] [{test['level']:7s}] {test['question']}")
        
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
                'Match_Type': 'error'
            })
            stats[test['level']]['total'] += 1
            continue
        
        gold_df, gold_err = execute_sql(test['gold_sql'])
        gen_df, gen_err = execute_sql(gen_sql)
        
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
        
        if normalize_sql(gen_sql) == normalize_sql(test['gold_sql']):
            em_result = "PASS"
            em_pass += 1
            stats[test['level']]['em'] += 1
        else:
            em_result = "FAIL"
        
        stats[test['level']]['total'] += 1
        
        print(f"      EX: {ex_result}  EM: {em_result}  [{match_type}]")
        sql_preview = gen_sql[:80] + "..." if len(gen_sql) > 80 else gen_sql
        print(f"      SQL: {sql_preview}\n")
        
        results.append({
            'ID': test['id'],
            'Level': test['level'],
            'Question': test['question'],
            'Gold_SQL': test['gold_sql'],
            'Generated_SQL': gen_sql,
            'EX': ex_result,
            'EM': em_result,
            'Match_Type': match_type
        })
    
    print_detailed_summary(results, ex_pass, em_pass, stats, start_time)
    
    df_results = pd.DataFrame(results)
    csv_filename = f"banking_evaluation_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    df_results.to_csv(csv_filename, index=False)
    print(f"\nDetailed results saved to: {csv_filename}")
    
    txt_filename = f"banking_evaluation_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    with open(txt_filename, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("BANKING NL2SQL EVALUATION REPORT\n")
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
    if not os.path.exists(DB_FILE):
        print(f"ERROR: Database file '{DB_FILE}' not found!")
        print("Please ensure the database exists before running evaluation.")
        exit(1)
    
    if not os.getenv("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY not found in .env file!")
        print("Please create a .env file with your API key.")
        exit(1)
    
    run_evaluation()