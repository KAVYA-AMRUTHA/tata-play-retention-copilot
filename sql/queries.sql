
-- QUERY 1: Revenue by plan
SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue,
    ROUND(AVG(r.amount_inr), 2) AS average_recharge,
    COUNT(DISTINCT r.subscriber_id) AS subscriber_count
FROM recharges r
INNER JOIN subscribers s
    ON r.subscriber_id = s.subscriber_id
INNER JOIN plans p
    ON s.plan_id = p.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue DESC;


-- QUERY 2: Subscribers who never successfully recharged
SELECT
    s.subscriber_id,
    s.city,
    s.plan_id,
    s.tenure_months
FROM subscribers s
LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
    AND r.status = 'success'
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id;


-- QUERY 3: Rank subscribers within each city
WITH subscriber_totals AS (
    SELECT
        s.city,
        s.subscriber_id,
        SUM(r.amount_inr) AS total_amount
    FROM subscribers s
    INNER JOIN recharges r
        ON s.subscriber_id = r.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.city, s.subscriber_id
)
SELECT
    city,
    subscriber_id,
    total_amount,
    RANK() OVER (
        PARTITION BY city
        ORDER BY total_amount DESC
    ) AS spending_rank,
    DENSE_RANK() OVER (
        PARTITION BY city
        ORDER BY total_amount DESC
    ) AS dense_spending_rank,
    ROW_NUMBER() OVER (
        PARTITION BY city
        ORDER BY total_amount DESC, subscriber_id
    ) AS row_num
FROM subscriber_totals
ORDER BY city, row_num;


-- QUERY 4: Running total for TP00010
SELECT
    recharge_id,
    subscriber_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (
        ORDER BY recharge_date, recharge_id
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010'
    AND status = 'success'
ORDER BY recharge_date, recharge_id;
