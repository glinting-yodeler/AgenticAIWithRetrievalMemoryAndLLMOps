-- Part 2, Task 2.1: governed Meridian structured tables.
-- Monetary values are stored in raw Japanese yen.

CREATE OR REPLACE TABLE cs4603.default.meridian_segment_financials (
  fiscal_year INT COMMENT 'Meridian fiscal year represented as a four-digit year and ending March 31.',
  segment STRING COMMENT 'Normalized name of one Meridian reportable business segment.',
  revenue_yen DECIMAL(20,0) COMMENT 'Segment revenue in raw Japanese yen.',
  operating_income_yen DECIMAL(20,0) COMMENT 'Segment operating income in raw Japanese yen.',
  units_sold BIGINT COMMENT 'Units sold for product segments; null when units are not applicable or not reported.',
  operating_margin_pct DOUBLE COMMENT 'Operating income divided by revenue, multiplied by 100; 6.0 means 6 percent.',
  source_reference STRING COMMENT 'Annual-report page and section supporting the row or its reported control total.',
  is_synthetic BOOLEAN COMMENT 'True only when the row was constructed because the report lacks a prior-year segment breakdown.',
  derivation_notes STRING COMMENT 'Conversion, formula, and synthetic-allocation notes needed to interpret the row.'
)
USING DELTA
COMMENT 'Meridian segment financials at one row per fiscal year and reportable segment. Monetary values are raw Japanese yen; FY2022 segment allocations are explicitly synthetic.';

INSERT INTO cs4603.default.meridian_segment_financials VALUES
  (2022, 'Automobile', 11000000000000, 430000000000, 3680000, 3.909090909090909, 'Annual Report PDF p.4 (FY2022 consolidated totals); PDF p.3 (vehicle units where applicable)', TRUE, 'Automobile units use the directly reported FY2022 global vehicle total; FY2022 segment revenue and operating income are a synthetic allocation because the report supplies only FY2023 segment detail. The four rows reconcile exactly to directly reported FY2022 consolidated revenue of ¥14,550B and operating profit of ¥905B. Margin is operating income / revenue * 100.'),
  (2022, 'Motorcycle', 2200000000000, 300000000000, 17000000, 13.636363636363635, 'Annual Report PDF p.4 (FY2022 consolidated totals); PDF p.3 (vehicle units where applicable)', TRUE, 'Motorcycle units are a synthetic estimate; FY2022 segment revenue and operating income are a synthetic allocation because the report supplies only FY2023 segment detail. The four rows reconcile exactly to directly reported FY2022 consolidated revenue of ¥14,550B and operating profit of ¥905B. Margin is operating income / revenue * 100.'),
  (2022, 'Financial Services', 1000000000000, 155000000000, NULL, 15.5, 'Annual Report PDF p.4 (FY2022 consolidated totals); PDF p.3 (vehicle units where applicable)', TRUE, 'FY2022 segment revenue and operating income are a synthetic allocation because the report supplies only FY2023 segment detail. The four rows reconcile exactly to directly reported FY2022 consolidated revenue of ¥14,550B and operating profit of ¥905B. Margin is operating income / revenue * 100.'),
  (2022, 'Power Products & Other', 350000000000, 20000000000, NULL, 5.714285714285714, 'Annual Report PDF p.4 (FY2022 consolidated totals); PDF p.3 (vehicle units where applicable)', TRUE, 'FY2022 segment revenue and operating income are a synthetic allocation because the report supplies only FY2023 segment detail. The four rows reconcile exactly to directly reported FY2022 consolidated revenue of ¥14,550B and operating profit of ¥905B. Margin is operating income / revenue * 100.'),
  (2023, 'Automobile', 12900000000000, 560000000000, 4070000, 4.341085271317829, 'Annual Report PDF p.7, Segment Information; PDF p.6, About Meridian (units where applicable)', FALSE, 'Units use the directly reported global vehicle total. Monetary figures are directly reported in ¥ billions and converted to raw yen by multiplying by 1e9. Margin is operating income / revenue * 100.'),
  (2023, 'Motorcycle', 2510000000000, 360000000000, 18500000, 14.342629482071713, 'Annual Report PDF p.7, Segment Information; PDF p.6, About Meridian (units where applicable)', FALSE, 'Units use the directly reported motorcycle total. Monetary figures are directly reported in ¥ billions and converted to raw yen by multiplying by 1e9. Margin is operating income / revenue * 100.'),
  (2023, 'Financial Services', 1100000000000, 180000000000, NULL, 16.363636363636363, 'Annual Report PDF p.7, Segment Information; PDF p.6, About Meridian (units where applicable)', FALSE, 'Units are not applicable and remain null. Monetary figures are directly reported in ¥ billions and converted to raw yen by multiplying by 1e9. Margin is operating income / revenue * 100.'),
  (2023, 'Power Products & Other', 400000000000, 24000000000, NULL, 6.0, 'Annual Report PDF p.7, Segment Information; PDF p.6, About Meridian (units where applicable)', FALSE, 'Units are not applicable and remain null. Monetary figures are directly reported in ¥ billions and converted to raw yen by multiplying by 1e9. Margin is operating income / revenue * 100.');

CREATE OR REPLACE TABLE cs4603.default.meridian_income_statement (
  fiscal_year INT COMMENT 'Meridian fiscal year represented as a four-digit year and ending March 31.',
  line_item STRING COMMENT 'Normalized consolidated statement-of-operations line-item name.',
  amount_yen DECIMAL(20,0) COMMENT 'Reported line-item amount in raw Japanese yen; expenses shown in parentheses are negative.',
  source_reference STRING COMMENT 'Annual-report page and section from which the value was obtained.',
  is_synthetic BOOLEAN COMMENT 'True only when a value was constructed because the report did not provide it.',
  derivation_notes STRING COMMENT 'Unit conversion and any derivation or synthetic-data assumptions for the row.'
)
USING DELTA
COMMENT 'Meridian consolidated statement of operations at one row per fiscal year and line item. Monetary values are raw Japanese yen.';

INSERT INTO cs4603.default.meridian_income_statement VALUES
  (2022, 'Net revenue', 14550000000000, 'Annual Report PDF p.5, Consolidated Statement of Operations', FALSE, 'Directly reported in ¥ billions; converted to raw yen by multiplying by 1e9.'),
  (2023, 'Net revenue', 16910000000000, 'Annual Report PDF p.5, Consolidated Statement of Operations', FALSE, 'Directly reported in ¥ billions; converted to raw yen by multiplying by 1e9.'),
  (2022, 'Cost of sales', -11780000000000, 'Annual Report PDF p.5, Consolidated Statement of Operations', FALSE, 'Directly reported in ¥ billions; parentheses are stored as a negative amount; converted to raw yen by multiplying by 1e9.'),
  (2023, 'Cost of sales', -13560000000000, 'Annual Report PDF p.5, Consolidated Statement of Operations', FALSE, 'Directly reported in ¥ billions; parentheses are stored as a negative amount; converted to raw yen by multiplying by 1e9.'),
  (2022, 'Gross profit', 2770000000000, 'Annual Report PDF p.5, Consolidated Statement of Operations', FALSE, 'Directly reported in ¥ billions; converted to raw yen by multiplying by 1e9.'),
  (2023, 'Gross profit', 3350000000000, 'Annual Report PDF p.5, Consolidated Statement of Operations', FALSE, 'Directly reported in ¥ billions; converted to raw yen by multiplying by 1e9.'),
  (2022, 'SG&A expenses', -1050000000000, 'Annual Report PDF p.5, Consolidated Statement of Operations', FALSE, 'Directly reported in ¥ billions; parentheses are stored as a negative amount; converted to raw yen by multiplying by 1e9.'),
  (2023, 'SG&A expenses', -1346000000000, 'Annual Report PDF p.5, Consolidated Statement of Operations', FALSE, 'Directly reported in ¥ billions; parentheses are stored as a negative amount; converted to raw yen by multiplying by 1e9.'),
  (2022, 'R&D expense', -815000000000, 'Annual Report PDF p.5, Consolidated Statement of Operations', FALSE, 'Directly reported in ¥ billions; parentheses are stored as a negative amount; converted to raw yen by multiplying by 1e9.'),
  (2023, 'R&D expense', -880000000000, 'Annual Report PDF p.5, Consolidated Statement of Operations', FALSE, 'Directly reported in ¥ billions; parentheses are stored as a negative amount; converted to raw yen by multiplying by 1e9.'),
  (2022, 'Operating profit', 905000000000, 'Annual Report PDF p.5, Consolidated Statement of Operations', FALSE, 'Directly reported in ¥ billions; converted to raw yen by multiplying by 1e9.'),
  (2023, 'Operating profit', 1124000000000, 'Annual Report PDF p.5, Consolidated Statement of Operations', FALSE, 'Directly reported in ¥ billions; converted to raw yen by multiplying by 1e9.'),
  (2022, 'Finance income, net', 62000000000, 'Annual Report PDF p.5, Consolidated Statement of Operations', FALSE, 'Directly reported in ¥ billions; converted to raw yen by multiplying by 1e9.'),
  (2023, 'Finance income, net', 78000000000, 'Annual Report PDF p.5, Consolidated Statement of Operations', FALSE, 'Directly reported in ¥ billions; converted to raw yen by multiplying by 1e9.'),
  (2022, 'Share of profit of associates', 140000000000, 'Annual Report PDF p.5, Consolidated Statement of Operations', FALSE, 'Directly reported in ¥ billions; converted to raw yen by multiplying by 1e9.'),
  (2023, 'Share of profit of associates', 168000000000, 'Annual Report PDF p.5, Consolidated Statement of Operations', FALSE, 'Directly reported in ¥ billions; converted to raw yen by multiplying by 1e9.'),
  (2022, 'Profit before tax', 1107000000000, 'Annual Report PDF p.5, Consolidated Statement of Operations', FALSE, 'Directly reported in ¥ billions; converted to raw yen by multiplying by 1e9.'),
  (2023, 'Profit before tax', 1370000000000, 'Annual Report PDF p.5, Consolidated Statement of Operations', FALSE, 'Directly reported in ¥ billions; converted to raw yen by multiplying by 1e9.'),
  (2022, 'Income tax expense', -360000000000, 'Annual Report PDF p.5, Consolidated Statement of Operations', FALSE, 'Directly reported in ¥ billions; parentheses are stored as a negative amount; converted to raw yen by multiplying by 1e9.'),
  (2023, 'Income tax expense', -233000000000, 'Annual Report PDF p.5, Consolidated Statement of Operations', FALSE, 'Directly reported in ¥ billions; parentheses are stored as a negative amount; converted to raw yen by multiplying by 1e9.'),
  (2022, 'Profit for the year', 747000000000, 'Annual Report PDF p.5, Consolidated Statement of Operations', FALSE, 'Directly reported in ¥ billions; converted to raw yen by multiplying by 1e9.'),
  (2023, 'Profit for the year', 1137000000000, 'Annual Report PDF p.5, Consolidated Statement of Operations', FALSE, 'Directly reported in ¥ billions; converted to raw yen by multiplying by 1e9.'),
  (2022, 'Net income attributable to owners', 707000000000, 'Annual Report PDF p.5, Consolidated Statement of Operations', FALSE, 'Directly reported in ¥ billions; converted to raw yen by multiplying by 1e9.'),
  (2023, 'Net income attributable to owners', 1107000000000, 'Annual Report PDF p.5, Consolidated Statement of Operations', FALSE, 'Directly reported in ¥ billions; converted to raw yen by multiplying by 1e9.'),
  (2022, 'Net income attributable to NCI', 40000000000, 'Annual Report PDF p.5, Consolidated Statement of Operations', FALSE, 'Directly reported in ¥ billions; converted to raw yen by multiplying by 1e9.'),
  (2023, 'Net income attributable to NCI', 30000000000, 'Annual Report PDF p.5, Consolidated Statement of Operations', FALSE, 'Directly reported in ¥ billions; converted to raw yen by multiplying by 1e9.');

-- Sample and ranking queries.
SELECT *
FROM cs4603.default.meridian_segment_financials
ORDER BY fiscal_year, revenue_yen DESC;

SELECT *
FROM cs4603.default.meridian_income_statement
ORDER BY fiscal_year, line_item;

SELECT fiscal_year,
       SUM(revenue_yen) AS segment_revenue_total_yen
FROM cs4603.default.meridian_segment_financials
GROUP BY fiscal_year
ORDER BY fiscal_year;

SELECT fiscal_year,
       segment,
       revenue_yen,
       operating_income_yen,
       operating_margin_pct
FROM cs4603.default.meridian_segment_financials
ORDER BY fiscal_year, revenue_yen DESC;

-- Duplicate logical-key checks: both must return zero rows.
SELECT fiscal_year, segment, COUNT(*) AS duplicate_count
FROM cs4603.default.meridian_segment_financials
GROUP BY fiscal_year, segment
HAVING COUNT(*) > 1;

SELECT fiscal_year, line_item, COUNT(*) AS duplicate_count
FROM cs4603.default.meridian_income_statement
GROUP BY fiscal_year, line_item
HAVING COUNT(*) > 1;

-- Derived-margin verification: must return zero rows.
SELECT fiscal_year, segment, operating_margin_pct,
       operating_income_yen / NULLIF(revenue_yen, 0) * 100 AS recomputed_margin_pct
FROM cs4603.default.meridian_segment_financials
WHERE ABS(
  operating_margin_pct
  - operating_income_yen / NULLIF(revenue_yen, 0) * 100
) > 1e-9;

-- Reconcile segment totals to directly reported consolidated controls.
SELECT fiscal_year,
       SUM(revenue_yen) AS segment_revenue_total_yen,
       SUM(operating_income_yen) AS segment_operating_income_total_yen
FROM cs4603.default.meridian_segment_financials
GROUP BY fiscal_year
ORDER BY fiscal_year;

-- Metadata/governance evidence.
DESCRIBE TABLE EXTENDED cs4603.default.meridian_segment_financials;
DESCRIBE TABLE EXTENDED cs4603.default.meridian_income_statement;
SHOW CREATE TABLE cs4603.default.meridian_segment_financials;
SHOW CREATE TABLE cs4603.default.meridian_income_statement;
SHOW GRANTS ON TABLE cs4603.default.meridian_segment_financials;
SHOW GRANTS ON TABLE cs4603.default.meridian_income_statement;
