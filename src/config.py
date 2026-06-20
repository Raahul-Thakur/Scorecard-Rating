RANDOM_STATE = 42
TARGET_COL = "default"  # 1 = default, 0 = non-default

# Example feature lists (edit to match your dataset)
NUM_FEATURES = ["monthly_income", "credit_utilization", "payment_delay_days", "account_age_months", "num_complaints"]
CAT_FEATURES = ["employment_type", "region"]  # optional

# Score scale (classic scorecard scaling)
SCORE_MIN = 300
SCORE_MAX = 900
PDO = 50                 # points to double the odds
BASE_SCORE = 600         # score at base odds
BASE_ODDS = 50           # odds = good:bad at base score (e.g., 50:1)

# Basel-ish PD bands (example; adjust to your policy)
PD_BANDS = [
    (0.0000, 0.0020, "AAA"),
    (0.0020, 0.0100, "AA"),
    (0.0100, 0.0300, "A"),
    (0.0300, 0.0800, "BBB"),
    (0.0800, 0.1500, "BB"),
    (0.1500, 0.2500, "B"),
    (0.2500, 1.0000, "CCC/C"),
]
