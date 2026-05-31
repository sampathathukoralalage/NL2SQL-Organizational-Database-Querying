"""
app.py — Banking NL2SQL Analytics System
========================================
Features:
  • NL2SQL Query tab
  • Clean chat-style answer with data output
  • Banking Overview tab
  • Banking Dashboard tab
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

DB_FILE = "bank_sqlite.db"
DEBUG_MODE = False


SCHEMA = """
Database: SQLite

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
1. Listing customers:
   SELECT c.customer_id, c.first_name, c.last_name, c.email, c.city, c.credit_score, c.created_at
   FROM customers c

2. Listing accounts:
   SELECT a.account_id, a.customer_id, a.account_type, a.balance_usd, a.open_date
   FROM accounts a

3. Listing cards:
   SELECT cd.card_id, cd.account_id, cd.card_type, cd.expiration_date
   FROM cards cd

4. Listing merchants:
   SELECT m.merchant_id, m.merchant_name, m.city
   FROM merchants m

5. Listing branches:
   SELECT b.branch_id, b.branch_name, b.manager_name, b.city, b.country
   FROM branches b

6. Listing loans:
   SELECT l.loan_id, l.customer_id, l.loan_amount, l.interest_rate, l.start_date
   FROM loans l

7. Listing transactions:
   SELECT t.transaction_id, t.account_id, t.merchant_id, t.amount_usd, t.transaction_date
   FROM transactions t

JOIN RULES:
• Accounts with customer details:
  accounts a JOIN customers c ON a.customer_id = c.customer_id

• Cards with account details:
  cards cd JOIN accounts a ON cd.account_id = a.account_id

• Cards with customer details:
  cards cd JOIN accounts a ON cd.account_id = a.account_id
  JOIN customers c ON a.customer_id = c.customer_id

• Loans with customer details:
  loans l JOIN customers c ON l.customer_id = c.customer_id

• Transactions with account details:
  transactions t JOIN accounts a ON t.account_id = a.account_id

• Transactions with customer details:
  transactions t JOIN accounts a ON t.account_id = a.account_id
  JOIN customers c ON a.customer_id = c.customer_id

• Transactions with merchant details:
  transactions t JOIN merchants m ON t.merchant_id = m.merchant_id

• Full transaction details:
  transactions t
  JOIN accounts a ON t.account_id = a.account_id
  JOIN customers c ON a.customer_id = c.customer_id
  JOIN merchants m ON t.merchant_id = m.merchant_id

COUNT RULES:
• how many customers → SELECT COUNT(*) AS total_customers FROM customers
• how many accounts → SELECT COUNT(*) AS total_accounts FROM accounts
• how many cards → SELECT COUNT(*) AS total_cards FROM cards
• how many merchants → SELECT COUNT(*) AS total_merchants FROM merchants
• how many branches → SELECT COUNT(*) AS total_branches FROM branches
• how many loans → SELECT COUNT(*) AS total_loans FROM loans
• how many transactions → SELECT COUNT(*) AS total_transactions FROM transactions

Do not include names or other columns in COUNT queries.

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

Use correct date column:
• customers joined / created → c.created_at
• accounts opened → a.open_date
• cards expire / expired → cd.expiration_date
• loans started → l.start_date
• transactions made → t.transaction_date

AGGREGATION RULES:
• Total balance:
  ROUND(SUM(a.balance_usd), 2) AS total_balance

• Average balance:
  ROUND(AVG(a.balance_usd), 2) AS avg_balance

• Total transaction amount:
  ROUND(SUM(t.amount_usd), 2) AS total_transaction_amount

• Average transaction amount:
  ROUND(AVG(t.amount_usd), 2) AS avg_transaction_amount

• Total loan amount:
  ROUND(SUM(l.loan_amount), 2) AS total_loan_amount

• Average loan amount:
  ROUND(AVG(l.loan_amount), 2) AS avg_loan_amount

• Average credit score:
  ROUND(AVG(c.credit_score), 2) AS avg_credit_score

• Average interest rate:
  ROUND(AVG(l.interest_rate), 2) AS avg_interest_rate

• GROUP BY queries must ORDER BY aggregate DESC by default.

COMMON INTENT RULES:
• highest balance accounts → ORDER BY a.balance_usd DESC
• lowest balance accounts → ORDER BY a.balance_usd ASC
• richest customers / highest balance customers → GROUP BY customer and SUM(a.balance_usd)
• customers with low credit score → c.credit_score < 600
• customers with excellent credit score → c.credit_score >= 750
• high value transactions → ORDER BY t.amount_usd DESC
• largest loans → ORDER BY l.loan_amount DESC
• highest interest loans → ORDER BY l.interest_rate DESC
• most transactions by customer → GROUP BY customer and COUNT(t.transaction_id)
• most transactions by merchant → GROUP BY merchant and COUNT(t.transaction_id)
• total spending by customer → GROUP BY customer and SUM(t.amount_usd)
• total spending by merchant → GROUP BY merchant and SUM(t.amount_usd)
• accounts by type → GROUP BY a.account_type
• cards by type → GROUP BY cd.card_type
• customers by city → GROUP BY c.city
• merchants by city → GROUP BY m.city
• branches by country → GROUP BY b.country

FEW-SHOT EXAMPLES:

Q: Show all customers
A: {{"sql": "SELECT c.customer_id, c.first_name, c.last_name, c.email, c.city, c.credit_score, c.created_at FROM customers c", "explanation": "Lists all customers with their contact and credit details.", "columns_used": []}}

Q: How many customers are there?
A: {{"sql": "SELECT COUNT(*) AS total_customers FROM customers", "explanation": "Counts all customers.", "columns_used": []}}

Q: Show customers with credit score above 750
A: {{"sql": "SELECT c.customer_id, c.first_name, c.last_name, c.email, c.city, c.credit_score, c.created_at FROM customers c WHERE c.credit_score > 750", "explanation": "Lists customers with credit scores above 750.", "columns_used": ["credit_score"]}}

Q: Show highest balance accounts
A: {{"sql": "SELECT a.account_id, a.customer_id, a.account_type, a.balance_usd, a.open_date FROM accounts a ORDER BY a.balance_usd DESC", "explanation": "Lists accounts ordered by highest balance first.", "columns_used": ["balance_usd"]}}

Q: What is the total balance by account type?
A: {{"sql": "SELECT a.account_type, ROUND(SUM(a.balance_usd), 2) AS total_balance FROM accounts a GROUP BY a.account_type ORDER BY total_balance DESC", "explanation": "Calculates total account balance grouped by account type.", "columns_used": ["account_type", "balance_usd"]}}

Q: Show the largest transactions with merchant names
A: {{"sql": "SELECT t.transaction_id, t.account_id, m.merchant_name, m.city, t.amount_usd, t.transaction_date FROM transactions t JOIN merchants m ON t.merchant_id = m.merchant_id ORDER BY t.amount_usd DESC", "explanation": "Lists transactions ordered by highest amount with merchant details.", "columns_used": ["amount_usd", "merchant_id"]}}

Q: Which customers have the largest loans?
A: {{"sql": "SELECT c.customer_id, c.first_name, c.last_name, c.city, l.loan_id, l.loan_amount, l.interest_rate, l.start_date FROM loans l JOIN customers c ON l.customer_id = c.customer_id ORDER BY l.loan_amount DESC", "explanation": "Lists customers and their loans ordered by largest loan amount.", "columns_used": ["loan_amount"]}}

Q: Show expired cards
A: {{"sql": "SELECT cd.card_id, cd.account_id, cd.card_type, cd.expiration_date FROM cards cd WHERE cd.expiration_date < date('now')", "explanation": "Lists cards with expiration dates before today.", "columns_used": ["expiration_date"]}}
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

Write a short natural banking analytics answer.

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
                    "content": "You answer like a concise banking analyst. No AI-style filler."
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

    def count_query(sql):
        try:
            c.execute(sql)
            return c.fetchone()[0]
        except Exception:
            return 0

    total_customers = count_query("SELECT COUNT(*) FROM customers")
    total_accounts = count_query("SELECT COUNT(*) FROM accounts")
    total_cards = count_query("SELECT COUNT(*) FROM cards")
    total_merchants = count_query("SELECT COUNT(*) FROM merchants")
    total_branches = count_query("SELECT COUNT(*) FROM branches")
    total_loans = count_query("SELECT COUNT(*) FROM loans")
    total_transactions = count_query("SELECT COUNT(*) FROM transactions")

    try:
        c.execute("SELECT ROUND(SUM(balance_usd), 2) FROM accounts")
        total_balance = c.fetchone()[0] or 0
    except Exception:
        total_balance = 0

    try:
        c.execute("SELECT ROUND(SUM(loan_amount), 2) FROM loans")
        total_loan_amount = c.fetchone()[0] or 0
    except Exception:
        total_loan_amount = 0

    try:
        c.execute("SELECT ROUND(SUM(amount_usd), 2) FROM transactions")
        total_transaction_amount = c.fetchone()[0] or 0
    except Exception:
        total_transaction_amount = 0

    try:
        c.execute("SELECT ROUND(AVG(credit_score), 2) FROM customers")
        avg_credit_score = c.fetchone()[0] or 0
    except Exception:
        avg_credit_score = 0

    conn.close()

    return {
        "total_customers": total_customers,
        "total_accounts": total_accounts,
        "total_cards": total_cards,
        "total_merchants": total_merchants,
        "total_branches": total_branches,
        "total_loans": total_loans,
        "total_transactions": total_transactions,
        "total_balance": total_balance,
        "total_loan_amount": total_loan_amount,
        "total_transaction_amount": total_transaction_amount,
        "avg_credit_score": avg_credit_score,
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
        parts.append("🔗 **Table Join:** Combines related banking records.")

    if "where" in low:
        parts.append("🎯 **Filtering:** Filters records according to your question.")

    if "group by" in low:
        parts.append("📊 **Grouping:** Groups records to calculate summaries.")

    if "order by" in low:
        parts.append("📋 **Sorting:** Orders results by the most relevant value.")

    if any(a in low for a in ["count(", "sum(", "avg(", "min(", "max("]):
        parts.append("🔢 **Aggregation:** Calculates a count, total, average, minimum, or maximum.")

    if "balance_usd" in low:
        parts.append("💰 **Balance Analysis:** Uses account balance values.")

    if "amount_usd" in low:
        parts.append("💳 **Transaction Analysis:** Uses transaction amount values.")

    if "loan_amount" in low or "interest_rate" in low:
        parts.append("🏦 **Loan Analysis:** Uses loan amount or interest rate values.")

    if "credit_score" in low:
        parts.append("⭐ **Credit Score Analysis:** Uses customer credit score values.")

    if "expiration_date" in low:
        parts.append("💳 **Card Expiry Check:** Uses card expiration dates.")

    if columns_used:
        parts.append(f"📌 **Fields used:** {', '.join(columns_used)}")

    if not parts:
        parts.append("ℹ️ Retrieves matching banking records using your question criteria.")

    return "\n\n".join(parts)


def render_banking_overview_ui():
    st.title("🏦 Banking Overview")
    st.caption("Quick overview of your banking database.")

    try:
        s = get_db_summary()
    except Exception as e:
        st.error(f"Could not load summary: {e}")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers", s["total_customers"])
    c2.metric("Accounts", s["total_accounts"])
    c3.metric("Cards", s["total_cards"])
    c4.metric("Transactions", s["total_transactions"])

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Loans", s["total_loans"])
    c6.metric("Merchants", s["total_merchants"])
    c7.metric("Branches", s["total_branches"])
    c8.metric("Avg Credit Score", s["avg_credit_score"])

    st.markdown("---")

    c9, c10, c11 = st.columns(3)
    c9.metric("Total Balance", f"${s['total_balance']:,.2f}")
    c10.metric("Total Loans", f"${s['total_loan_amount']:,.2f}")
    c11.metric("Transaction Volume", f"${s['total_transaction_amount']:,.2f}")

    st.markdown("---")

    try:
        accounts = load_table("accounts")
        customers = load_table("customers")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Accounts by Type")
            if not accounts.empty:
                st.bar_chart(accounts["account_type"].value_counts())

        with col2:
            st.subheader("Customers by City")
            if not customers.empty:
                st.bar_chart(customers["city"].value_counts().head(10))

        st.subheader("Recent Customers")
        if not customers.empty:
            st.dataframe(
                customers.sort_values("created_at", ascending=False).head(20),
                use_container_width=True,
                hide_index=True
            )

    except Exception as e:
        st.warning(f"Could not load overview charts: {e}")


def render_banking_dashboard_ui():
    st.title("📊 Banking Dashboard")
    st.caption("Analytics dashboard for accounts, loans, cards, and transactions.")

    try:
        customers = load_table("customers")
        accounts = load_table("accounts")
        cards = load_table("cards")
        loans = load_table("loans")
        transactions = load_table("transactions")
        merchants = load_table("merchants")
    except Exception as e:
        st.error(f"Could not load dashboard data: {e}")
        return

    m1, m2, m3, m4 = st.columns(4)

    if not accounts.empty:
        m1.metric("Average Balance", f"${accounts['balance_usd'].mean():,.2f}")
    else:
        m1.metric("Average Balance", "$0.00")

    if not loans.empty:
        m2.metric("Average Loan", f"${loans['loan_amount'].mean():,.2f}")
    else:
        m2.metric("Average Loan", "$0.00")

    if not transactions.empty:
        m3.metric("Average Transaction", f"${transactions['amount_usd'].mean():,.2f}")
    else:
        m3.metric("Average Transaction", "$0.00")

    if not customers.empty:
        m4.metric("Average Credit Score", f"{customers['credit_score'].mean():.2f}")
    else:
        m4.metric("Average Credit Score", "0")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Balance by Account Type")
        if not accounts.empty:
            balance_by_type = accounts.groupby("account_type")["balance_usd"].sum().sort_values(ascending=False)
            st.bar_chart(balance_by_type)

    with col2:
        st.subheader("Cards by Type")
        if not cards.empty:
            st.bar_chart(cards["card_type"].value_counts())

    col3, col4 = st.columns(2)

    with col3:
        st.subheader("Loan Amount by Interest Rate")
        if not loans.empty:
            loan_rate = loans.groupby("interest_rate")["loan_amount"].sum().sort_index()
            st.bar_chart(loan_rate)

    with col4:
        st.subheader("Transaction Volume by Merchant")
        try:
            conn = sqlite3.connect(DB_FILE)
            merchant_volume = pd.read_sql_query(
                """
                SELECT m.merchant_name, ROUND(SUM(t.amount_usd), 2) AS total_amount
                FROM transactions t
                JOIN merchants m ON t.merchant_id = m.merchant_id
                GROUP BY m.merchant_name
                ORDER BY total_amount DESC
                LIMIT 10
                """,
                conn
            )
            conn.close()

            if not merchant_volume.empty:
                st.bar_chart(merchant_volume.set_index("merchant_name")["total_amount"])
        except Exception:
            st.info("Merchant transaction chart unavailable.")

    st.markdown("---")

    try:
        conn = sqlite3.connect(DB_FILE)

        top_customers = pd.read_sql_query(
            """
            SELECT c.customer_id, c.first_name, c.last_name, c.city,
                   ROUND(SUM(a.balance_usd), 2) AS total_balance
            FROM customers c
            JOIN accounts a ON c.customer_id = a.customer_id
            GROUP BY c.customer_id, c.first_name, c.last_name, c.city
            ORDER BY total_balance DESC
            LIMIT 10
            """,
            conn
        )

        top_loans = pd.read_sql_query(
            """
            SELECT c.customer_id, c.first_name, c.last_name, c.city,
                   l.loan_id, l.loan_amount, l.interest_rate
            FROM loans l
            JOIN customers c ON l.customer_id = c.customer_id
            ORDER BY l.loan_amount DESC
            LIMIT 10
            """,
            conn
        )

        recent_transactions = pd.read_sql_query(
            """
            SELECT t.transaction_id, t.account_id, m.merchant_name,
                   t.amount_usd, t.transaction_date
            FROM transactions t
            JOIN merchants m ON t.merchant_id = m.merchant_id
            ORDER BY t.transaction_date DESC
            LIMIT 20
            """,
            conn
        )

        conn.close()

        col5, col6 = st.columns(2)

        with col5:
            st.subheader("Top Customers by Balance")
            st.dataframe(top_customers, use_container_width=True, hide_index=True)

        with col6:
            st.subheader("Largest Loans")
            st.dataframe(top_loans, use_container_width=True, hide_index=True)

        st.subheader("Recent Transactions")
        st.dataframe(recent_transactions, use_container_width=True, hide_index=True)

    except Exception as e:
        st.warning(f"Could not load dashboard tables: {e}")


st.set_page_config(
    page_title="Banking AI Assistant",
    layout="wide",
    page_icon="🏦"
)


if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "query_input" not in st.session_state:
    st.session_state.query_input = ""

if "auto_submit_question" not in st.session_state:
    st.session_state.auto_submit_question = False


with st.sidebar:
    st.title("🏦 Banking Assistant")
    st.markdown("---")

    try:
        s = get_db_summary()

        st.subheader("📊 Database Stats")

        c1, c2 = st.columns(2)
        c1.metric("Customers", s["total_customers"])
        c2.metric("Accounts", s["total_accounts"])

        c1.metric("Cards", s["total_cards"])
        c2.metric("Loans", s["total_loans"])

        c1.metric("Merchants", s["total_merchants"])
        c2.metric("Branches", s["total_branches"])

        st.metric("Total Balance", f"${s['total_balance']:,.2f}")
        st.metric("Transaction Volume", f"${s['total_transaction_amount']:,.2f}")

    except Exception:
        st.warning("Could not load DB stats.")

    st.markdown("---")
    st.subheader("💡 Example Questions")

    examples = [
        "Show all customers",
        "How many customers are there?",
        "Show customers with credit score above 750",
        "Show customers with low credit score",
        "Show highest balance accounts",
        "What is the total balance by account type?",
        "Show expired cards",
        "Show valid credit cards",
        "Show the largest transactions with merchant names",
        "Which customers have the largest loans?",
        "What is the average loan amount?",
        "Show total spending by merchant",
        "Show total spending by customer",
        "Which city has the most customers?",
        "Show branches in each country",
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
    "🏦 Banking Overview",
    "📊 Banking Dashboard"
])


with main_tab1:
    st.title("🏦 Natural Language Banking Query")
    st.caption("Ask questions about your banking data in plain English.")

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
        "Ask a question about your banking data:",
        key="query_input",
        placeholder='e.g. "Show customers with the highest account balances"',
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
    render_banking_overview_ui()


with main_tab3:
    render_banking_dashboard_ui()