# Data Dictionary

| Column | Type | Required | Description |
| --- | --- | --- | --- |
| `monthly_income` | Numeric | Yes | Customer monthly income. Higher values generally indicate stronger repayment capacity. |
| `credit_utilization` | Numeric | Yes | Revolving credit utilization ratio from `0` to `1`. Higher values can indicate higher credit stress. |
| `payment_delay_days` | Numeric | Yes | Average recent payment delay in days. Higher values increase default risk. |
| `account_age_months` | Numeric | Yes | Customer relationship age in months. Longer histories can reduce uncertainty. |
| `num_complaints` | Numeric | Yes | Count of recent customer complaints. Used as a behavioral risk signal. |
| `employment_type` | Categorical | Yes | Employment category such as `salaried`, `self_employed`, `contract`, or `unemployed`. |
| `region` | Categorical | Yes | Customer region such as `north`, `south`, `east`, or `west`. |
| `default` | Binary | Training only | Target variable. `1` means default, `0` means non-default. |

Scoring files should include all feature columns and exclude `default`.
