"""Part A: Data Foundation - Dataset inventory, schema inspection, cleaning, and SQLite export."""

import csv
import os
import sqlite3
import re
from datetime import date
from collections import Counter

# Q4 is also used by the regression tests so the pipeline query and
# its expected behavior cannot silently diverge from sql/queries.sql.
Q4_QUERY = """
    SELECT COUNT(DISTINCT s.subscriber_id) AS total_subs,
           COUNT(DISTINCT r.recharge_id) AS total_recharges,
           ROUND(
               1.0 * COUNT(DISTINCT r.recharge_id) /
               NULLIF(COUNT(DISTINCT s.subscriber_id), 0),
               2
           ) AS avg_recharges_per_sub
    FROM subscribers s
    LEFT JOIN recharges r ON s.subscriber_id = r.subscriber_id
"""

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
CLEAN_DIR = os.path.join(BASE_DIR, "data", "clean")
SQL_DIR = os.path.join(BASE_DIR, "sql")

# Ensure output directories exist
os.makedirs(CLEAN_DIR, exist_ok=True)
os.makedirs(SQL_DIR, exist_ok=True)


def read_csv(filename):
    """Read a CSV file and return list of dicts."""
    filepath = os.path.join(RAW_DIR, filename)
    with open(filepath, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader)


def write_csv(filename, rows, fieldnames):
    """Write a CSV file."""
    filepath = os.path.join(CLEAN_DIR, filename)
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(fieldnames)
        writer.writerows(rows)


def inspect_schema(filename):
    """Return schema (fieldnames) and sample rows for a CSV."""
    rows = read_csv(filename)
    fieldnames = list(rows[0].keys()) if rows else []
    sample = rows[:3] if len(rows) > 3 else rows
    return fieldnames, sample


def detect_duplicates(rows, id_field="subscriber_id"):
    """Detect duplicate IDs in a row list. Returns (count, ids)."""
    ids = [row[id_field] for row in rows]
    counts = Counter(ids)
    dups = {i: c for i, c in counts.items() if c > 1}
    total_dups = sum(c - 1 for c in counts.values() if c > 1)
    return total_dups, dups


def detect_missing_values(rows, fields):
    """Detect missing/empty values in specified fields."""
    missing = {}
    for field in fields:
        count = sum(1 for row in rows if not row.get(field, "").strip())
        missing[field] = count
    return missing


def detect_inconsistent_spelling(rows, field, sample_size=10):
    """Detect inconsistent capitalization/spelling in a field."""
    values = [row[field].strip() for row in rows if row.get(field, "").strip()]
    unique_vals = list(set(values))
    inconsistent = []
    for val in unique_vals[:sample_size]:
        variants = [v for v in values if v.lower() == val.lower() and v != val]
        if variants:
            inconsistent.append((val, variants[:3]))
    return inconsistent[:5]


def detect_invalid_values(rows, field, valid_check):
    """Detect invalid values in a field using a validation function."""
    invalid = []
    for i, row in enumerate(rows):
        val = row.get(field, "").strip()
        if val and not valid_check(val):
            invalid.append((i, val))
    return invalid


def clean_subscribers():
    """Clean the subscribers dataset."""
    rows = read_csv("subscribers.csv")

    # Fields to check for missing values
    missing_fields = ["age", "payment_mode", "auto_renew", "plan_id", "city"]
    missing = detect_missing_values(rows, missing_fields)
    print(f"Missing values analysis: {missing}")

    # Inconsistent city spelling
    city_inconsistencies = detect_inconsistent_spelling(rows, "city")
    if city_inconsistencies:
        print(f"City spelling inconsistencies: {city_inconsistencies}")

    # Invalid age values
    def valid_age(val):
        try:
            v = int(val)
            return 18 <= v <= 70
        except (ValueError, TypeError):
            return False

    invalid_ages = detect_invalid_values(rows, "age", valid_age)
    print(f"Invalid age entries: {len(invalid_ages)}")

    # Invalid payment mode
    valid_payments = {"UPI", "Card", "NetBanking", "Cash"}
    invalid_payments = detect_invalid_values(rows, "payment_mode", lambda v: v in valid_payments)
    print(f"Invalid payment mode entries: {len(invalid_payments)}")

    # Clean: blank invalid age/payment values and normalize city names
    cleaned = []
    seen_ids = set()
    for row in rows:
        # Skip if subscriber_id already seen (remove exact dups)
        sid = row.get("subscriber_id", "").strip()
        if not sid or sid in seen_ids:
            continue
        seen_ids.add(sid)

        # Normalize city - handle alternate spellings
        city = row.get("city", "").strip()
        city_alt_map = {
            "Madras": "Chennai",
            "Bombay": "Mumbai",
            "Bangalore": "Bengaluru",
            "BENGALURU ": "Bengaluru",
            "New Delhi": "Delhi",
            "Hyd": "Hyderabad",
            "PUNE": "Pune",
            "Calcutta": "Kolkata",
        }
        city = city_alt_map.get(city, city)

        # Normalize invalid values to blanks so downstream imputers can handle them.
        age = row.get("age", "").strip()
        if not valid_age(age):
            age = ""

        payment = row.get("payment_mode", "").strip()
        payment_lookup = {value.casefold(): value for value in valid_payments}
        payment = payment_lookup.get(payment.casefold(), "")

        # Normalize auto_renew
        auto = row.get("auto_renew", "").strip()
        auto = auto.capitalize() if auto else ""

        cleaned.append([
            sid,
            city,
            row.get("plan_id", "").strip(),
            row.get("tenure_months", "").strip(),
            age,
            payment,
            auto,
            row.get("add_on_count", "").strip(),
            row.get("monthly_recharge_inr", "").strip(),
            row.get("hours_watched_per_week", "").strip(),
            row.get("hd_hours_per_week", "").strip(),
            row.get("sports_hours_per_week", "").strip(),
            row.get("channels_watched", "").strip(),
            row.get("support_calls_90d", "").strip(),
            row.get("closure_request_logged", "").strip(),
            row.get("next_cycle_recharge_inr", "").strip(),
            row.get("churned", "").strip(),
        ])

    # Write cleaned subscribers.csv
    fieldnames = [
        "subscriber_id", "city", "plan_id", "tenure_months", "age",
        "payment_mode", "auto_renew", "add_on_count", "monthly_recharge_inr",
        "hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week",
        "channels_watched", "support_calls_90d", "closure_request_logged",
        "next_cycle_recharge_inr", "churned"
    ]
    write_csv("subscribers.csv", cleaned, fieldnames)
    print(f"Cleaned subscribers.csv: {len(cleaned)} rows")

    return cleaned


def clean_recharges():
    """Clean the recharges dataset."""
    rows = read_csv("recharges.csv")

    # Detect duplicate recharge IDs
    total_dups, dups = detect_duplicates(rows, "recharge_id")
    print(f"Recharge duplicates: {total_dups} extra rows")

    # Valid status values
    valid_statuses = {"success", "failed", "pending"}
    invalid_status = detect_invalid_values(rows, "status", lambda v: v in valid_statuses)
    print(f"Invalid status entries: {len(invalid_status)}")

    # Clean: remove duplicate rows (keep first occurrence)
    seen_ids = set()
    cleaned = []
    for row in rows:
        rid = row.get("recharge_id", "").strip()
        if rid in seen_ids:
            continue
        seen_ids.add(rid)

        # Normalize status
        status = row.get("status", "").strip().lower()
        if status not in valid_statuses:
            status = "pending"  # Default invalid status

        cleaned.append([
            rid,
            row.get("subscriber_id", "").strip(),
            row.get("recharge_date", "").strip(),
            row.get("amount_inr", "").strip(),
            status,
            row.get("channel", "").strip(),
        ])

    fieldnames = ["recharge_id", "subscriber_id", "recharge_date", "amount_inr", "status", "channel"]
    write_csv("recharges.csv", cleaned, fieldnames)
    print(f"Cleaned recharges.csv: {len(cleaned)} rows")

    return cleaned


def clean_plans():
    """Clean the plans dataset (already clean, just copy)."""
    import shutil
    src = os.path.join(RAW_DIR, "plans.csv")
    dst = os.path.join(CLEAN_DIR, "plans.csv")
    if os.path.exists(src):
        shutil.copy2(src, dst)
        print("Plans.csv copied to clean directory")
    return read_csv("plans.csv")


def create_sqlite_db(cleaned_subscribers, cleaned_recharges, tickets=None):
    """Create SQLite database from cleaned data."""
    db_path = os.path.join(BASE_DIR, "data", "tataplay.db")
    if os.path.exists(db_path):
        os.remove(db_path)

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # Create tables
    cursor.execute("""
        CREATE TABLE subscribers (
            subscriber_id TEXT PRIMARY KEY,
            city TEXT NOT NULL,
            plan_id TEXT NOT NULL,
            tenure_months INTEGER,
            age INTEGER,
            payment_mode TEXT,
            auto_renew TEXT,
            add_on_count INTEGER,
            monthly_recharge_inr REAL,
            hours_watched_per_week REAL,
            hd_hours_per_week REAL,
            sports_hours_per_week REAL,
            channels_watched INTEGER,
            support_calls_90d INTEGER,
            closure_request_logged TEXT,
            next_cycle_recharge_inr REAL,
            churned INTEGER
        )
    """)

    cursor.execute("""
        CREATE TABLE recharges (
            recharge_id TEXT PRIMARY KEY,
            subscriber_id TEXT NOT NULL,
            recharge_date TEXT NOT NULL,
            amount_inr REAL NOT NULL,
            status TEXT,
            channel TEXT
        )
    """)

    cursor.execute("""
        CREATE TABLE tickets (
            ticket_id TEXT PRIMARY KEY,
            subscriber_id TEXT,
            text TEXT NOT NULL,
            true_category TEXT NOT NULL
        )
    """)

    # Insert subscribers
    for row in cleaned_subscribers:
        try:
            cursor.execute("""
                INSERT OR REPLACE INTO subscribers
                (subscriber_id, city, plan_id, tenure_months, age, payment_mode,
                 auto_renew, add_on_count, monthly_recharge_inr, hours_watched_per_week,
                 hd_hours_per_week, sports_hours_per_week, channels_watched,
                 support_calls_90d, closure_request_logged, next_cycle_recharge_inr, churned)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, row)
        except sqlite3.Error as e:
            raise RuntimeError(f"Could not insert subscriber {row[0]} into SQLite: {e}") from e

    # Insert recharges
    for row in cleaned_recharges:
        try:
            cursor.execute("""
                INSERT OR REPLACE INTO recharges
                (recharge_id, subscriber_id, recharge_date, amount_inr, status, channel)
                VALUES (?, ?, ?, ?, ?, ?)
            """, row)
        except sqlite3.Error as e:
            raise RuntimeError(f"Could not insert recharge {row[0]} into SQLite: {e}") from e

    # Load source tickets so the Part D SQL analysis query is runnable.
    for row in tickets or []:
        try:
            cursor.execute(
                "INSERT OR REPLACE INTO tickets (ticket_id, subscriber_id, text, true_category) VALUES (?, ?, ?, ?)",
                [row.get("ticket_id"), row.get("subscriber_id"), row.get("text"), row.get("true_category")]
            )
        except sqlite3.Error as e:
            raise RuntimeError(f"Could not insert ticket {row.get('ticket_id')}: {e}") from e

    conn.commit()

    # Create views for business queries
    cursor.execute("""
        CREATE VIEW vw_churn_by_plan AS
        SELECT plan_id,
               COUNT(*) AS total,
               SUM(churned) AS churned_count,
               ROUND(100.0 * SUM(churned) / COUNT(*), 2) AS churn_rate_percent
        FROM subscribers
        GROUP BY plan_id
    """)

    cursor.execute("""
        CREATE VIEW vw_revenue_by_plan AS
        SELECT plan_id,
               COUNT(*) AS subscribers,
               ROUND(AVG(monthly_recharge_inr), 2) AS avg_monthly_revenue
        FROM subscribers
        GROUP BY plan_id
    """)

    cursor.execute("""
        CREATE VIEW vw_active_recharges AS
        SELECT subscriber_id, COUNT(*) AS recharge_count, SUM(amount_inr) AS total_spent
        FROM recharges
        WHERE status = 'success'
        GROUP BY subscriber_id
    """)

    cursor.execute("""
        CREATE VIEW vw_high_risk_subscribers AS
        SELECT s.subscriber_id, s.plan_id, s.tenure_months, s.age,
               s.city, s.churned,
               r.recharge_count, r.total_spent
        FROM subscribers s
        LEFT JOIN vw_active_recharges r ON s.subscriber_id = r.subscriber_id
        WHERE s.churned = 1
        ORDER BY s.tenure_months ASC
    """)

    conn.commit()
    conn.close()
    print(f"SQLite database created at {db_path}")


def sql_queries():
    """Run and document business SQL queries."""
    db_path = os.path.join(BASE_DIR, "data", "tataplay.db")
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    queries = {
        "Q1: Churn rate by plan": """
            SELECT plan_id,
                   total,
                   churned_count,
                   churn_rate_percent
            FROM vw_churn_by_plan
            ORDER BY churn_rate_percent DESC
        """,
        "Q2: Revenue by plan": """
            SELECT plan_id,
                   subscribers,
                   avg_monthly_revenue
            FROM vw_revenue_by_plan
            ORDER BY avg_monthly_revenue DESC
        """,
        "Q3: Top 10 high-risk subscribers by tenure": """
            SELECT subscriber_id, plan_id, tenure_months, age, city, churned
            FROM vw_high_risk_subscribers
            LIMIT 10
        """,
        "Q4: Average recharges per subscriber": Q4_QUERY,
        "Q5: Churned subscribers with failed recharges": """
            SELECT s.subscriber_id, s.plan_id, s.tenure_months,
                   s.city, r.status, r.amount_inr
            FROM subscribers s
            JOIN recharges r ON s.subscriber_id = r.subscriber_id
            WHERE s.churned = 1 AND r.status = 'failed'
            ORDER BY s.tenure_months
        """
    }

    print("\nSQL Query Results:")
    for name, query in queries.items():
        print(f"\n--- {name} ---")
        try:
            cursor.execute(query)
            cols = [desc[0] for desc in cursor.description]
            print(f"Columns: {cols}")
            for row in cursor.fetchall()[:5]:  # Show first 5 rows
                print(f"  {row}")
        except Exception as e:
            print(f"Error: {e}")

    conn.close()


def part_a_run():
    """Execute complete Part A data foundation pipeline."""
    print("=" * 60)
    print("PART A: Data Foundation")
    print("=" * 60)

    # Inspect raw schemas
    print("\n--- Schema Inspection ---")
    for fname in ["subscribers.csv", "recharges.csv", "plans.csv"]:
        fields, sample = inspect_schema(fname)
        print(f"\n{fname}: {len(read_csv(fname))} rows")
        print(f"  Fields: {fields[:5]}..." if len(fields) > 5 else f"  Fields: {fields}")
        print(f"  Sample: {sample[:2] if len(sample) > 2 else sample}")

    # Duplicate detection
    print("\n--- Duplicate Detection ---")
    sub_rows = read_csv("subscribers.csv")
    sub_dups, sub_dup_ids = detect_duplicates(sub_rows)
    print(f"Subscriber duplicates: {sub_dups} extra rows")
    if sub_dups > 0:
        print(f"  Duplicate IDs: {list(sub_dup_ids.keys())[:5]}...")

    rech_rows = read_csv("recharges.csv")
    rech_dups, rech_dup_ids = detect_duplicates(rech_rows, "recharge_id")
    print(f"Recharge duplicates: {rech_dups} extra rows")

    # Clean datasets
    print("\n--- Cleaning Datasets ---")
    subs = clean_subscribers()
    rech = clean_recharges()
    plans = clean_plans()

    # Create SQLite database
    print("\n--- Creating SQLite Database ---")
    ticket_rows = read_csv("tickets.csv") if os.path.exists(os.path.join(RAW_DIR, "tickets.csv")) else []
    create_sqlite_db(subs, rech, ticket_rows)

    # Run SQL queries
    print("\n--- SQL Business Queries ---")
    sql_queries()

    print("\n" + "=" * 60)
    print("Part A complete.")
    print("=" * 60)


if __name__ == "__main__":
    part_a_run()
