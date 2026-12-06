-- Part A: Data Foundation SQL Queries
-- =======================================

-- Q1: Churn rate by plan
SELECT plan_id,
       COUNT(*) AS total_subscribers,
       SUM(churned) AS churned_count,
       ROUND(100.0 * SUM(churned) / COUNT(*), 2) AS churn_rate_percent
FROM subscribers
GROUP BY plan_id
ORDER BY churn_rate_percent DESC;

-- Q2: Revenue by plan (average monthly revenue per subscriber)
SELECT plan_id,
       COUNT(*) AS subscribers,
       ROUND(AVG(monthly_recharge_inr), 2) AS avg_monthly_revenue
FROM subscribers
GROUP BY plan_id
ORDER BY avg_monthly_revenue DESC;

-- Q3: Top 10 high-risk subscribers (lowest tenure, highest risk)
SELECT subscriber_id,
       plan_id,
       tenure_months,
       age,
       city,
       churned
FROM subscribers
WHERE churned = 1
ORDER BY tenure_months ASC
LIMIT 10;

-- Q4: Average recharges per subscriber (including subscribers with zero recharges)
SELECT COUNT(DISTINCT s.subscriber_id) AS total_subscribers,
       COUNT(DISTINCT r.recharge_id) AS total_recharges,
       ROUND(1.0 * COUNT(DISTINCT r.recharge_id) / NULLIF(COUNT(DISTINCT s.subscriber_id), 0), 2) AS avg_recharges_per_subscriber
FROM subscribers s
LEFT JOIN recharges r ON s.subscriber_id = r.subscriber_id;

-- Q5: Churned subscribers with failed recharges
SELECT s.subscriber_id,
       s.plan_id,
       s.tenure_months,
       s.city,
       r.status,
       r.amount_inr
FROM subscribers s
JOIN recharges r ON s.subscriber_id = r.subscriber_id
WHERE s.churned = 1 AND r.status = 'failed'
ORDER BY s.tenure_months;

-- Q6: Subscribers with 3+ failed recharges in last 6 months (high-risk group)
SELECT s.subscriber_id,
       s.plan_id,
       s.tenure_months,
       s.city,
       COUNT(r.recharge_id) AS failed_recharges_6m
FROM subscribers s
JOIN recharges r ON s.subscriber_id = r.subscriber_id
WHERE r.status = 'failed'
  AND r.recharge_date >= '2025-10-01'
  AND r.recharge_date <= '2026-03-31'
GROUP BY s.subscriber_id, s.plan_id, s.tenure_months, s.city
HAVING COUNT(r.recharge_id) >= 3
ORDER BY failed_recharges_6m DESC, tenure_months ASC;

-- Part B: Churn Prediction SQL (feature extraction for model training)
-- ==================================================================

-- Q7: Subscriber feature summary for SQL business analysis
CREATE VIEW vw_churn_features AS
SELECT s.subscriber_id,
       s.plan_id,
       s.tenure_months,
       s.age,
       s.payment_mode,
       s.auto_renew,
       s.add_on_count,
       s.hours_watched_per_week,
       s.hd_hours_per_week,
       s.sports_hours_per_week,
       s.channels_watched,
       s.support_calls_90d,
       s.city,
       s.churned,
       COALESCE(r.recharge_count, 0) AS total_recharges,
       COALESCE(r.success_count, 0) AS successful_recharges,
       COALESCE(r.total_spent, 0) AS total_spent
FROM subscribers s
LEFT JOIN (
    SELECT subscriber_id,
           COUNT(*) AS recharge_count,
           SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END) AS success_count,
           SUM(CASE WHEN status = 'success' THEN amount_inr ELSE 0 END) AS total_spent
    FROM recharges
    GROUP BY subscriber_id
) r ON s.subscriber_id = r.subscriber_id;

-- Q8: Retention risk groups using observable subscriber information
CREATE VIEW vw_retention_targets AS
SELECT subscriber_id,
       plan_id,
       tenure_months,
       age,
       city,
       churned,
       total_recharges,
       total_spent,
       support_calls_90d,
       CASE
           WHEN churned = 1 THEN 'churned'
           WHEN support_calls_90d >= 5 AND tenure_months < 12 THEN 'high-risk-at-risk'
           WHEN support_calls_90d >= 3 THEN 'medium-risk'
           ELSE 'low-risk'
       END AS risk_category
FROM vw_churn_features;

-- Q9: Retention target summary (uses views created above)
SELECT risk_category,
       COUNT(*) AS subscriber_count,
       ROUND(AVG(support_calls_90d), 2) AS avg_support_calls
FROM vw_retention_targets
GROUP BY risk_category
ORDER BY subscriber_count DESC;

-- Part D: Support Copilot SQL
-- ==========================

-- Q10: Ticket category distribution
-- The tickets table is populated from data/raw/tickets.csv by Part A.
SELECT true_category,
       COUNT(*) AS ticket_count
FROM tickets
GROUP BY true_category
ORDER BY true_category;

-- Q11: Policy evaluation reference queries
-- These query the policy documents for grounded answers
-- (Specific queries depend on policy_eval.csv questions)