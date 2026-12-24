-- Task 1.2: governed scalar conversion for Meridian financial values.
CREATE OR REPLACE FUNCTION cs4603.default.to_billions(
    amount_yen DOUBLE COMMENT 'Raw monetary amount in Japanese yen; may be positive, zero, or negative.'
)
RETURNS DOUBLE
COMMENT 'Convert a raw Japanese yen amount to billions of yen by dividing by 1e9.'
RETURN amount_yen / 1e9;
