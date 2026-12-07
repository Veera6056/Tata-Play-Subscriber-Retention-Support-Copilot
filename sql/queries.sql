
-- Q1 Revenue by Plan

SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue,
    AVG(r.amount_inr) AS avg_revenue,
    COUNT(DISTINCT r.subscriber_id) AS subscribers
FROM recharges r
INNER JOIN subscribers s
    ON r.subscriber_id = s.subscriber_id
INNER JOIN plans p
    ON s.plan_id = p.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue DESC;

-- Q2 Subscribers Never Successfully Recharged

SELECT s.*
FROM subscribers s
LEFT JOIN recharges r
     ON s.subscriber_id = r.subscriber_id
    AND r.status = 'success'
WHERE r.recharge_id IS NULL;

-- Q3 Ranking Within City

WITH city_spend AS
(
    SELECT
        s.city,
        s.subscriber_id,
        SUM(r.amount_inr) AS total_amount
    FROM subscribers s
    JOIN recharges r
      ON s.subscriber_id = r.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.city,s.subscriber_id
)

SELECT
    city,
    subscriber_id,
    total_amount,

    RANK() OVER
    (
        PARTITION BY city
        ORDER BY total_amount DESC
    ) AS rank_num,

    DENSE_RANK() OVER
    (
        PARTITION BY city
        ORDER BY total_amount DESC
    ) AS dense_rank_num,

    ROW_NUMBER() OVER
    (
        PARTITION BY city
        ORDER BY total_amount DESC,
                 subscriber_id
    ) AS row_num
FROM city_spend;

-- Q4 Running Total

SELECT
    recharge_id,
    recharge_date,
    amount_inr,

    SUM(amount_inr) OVER
    (
        ORDER BY recharge_date,
                 recharge_id
    ) AS running_total

FROM recharges
WHERE subscriber_id='TP00010'
AND status='success'
ORDER BY recharge_date,recharge_id;
