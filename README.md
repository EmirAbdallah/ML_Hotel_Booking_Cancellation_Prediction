# ML_Hotel_Booking_Cancellation_Prediction
A machine learning models to predict cancellation booking for a hotel.

## Business Problem

Hotels lose revenue and operational efficiency when they can't anticipate cancellations. Without a way to predict which bookings are likely to cancel, hotels either under-prepare (hold every room as "will show," missing resale opportunities) or over-correct blindly (overbook without guidance, risking walked guests).

This project builds a classification model to predict `is_canceled` for a booking, optimized so that acting on a "will cancel" prediction (e.g., reselling the room) carries minimal risk of wrongly displacing a guest who would have actually shown up.

**Cost framing:** False Positives (predicting cancellation when the guest actually shows up → potential walked guest → relocation, compensation, reputational damage) are treated as more costly than False Negatives (missed cancellation → empty, unsold room). This informed every major design decision in the project, most notably the choice of evaluation metric.

## Dataset

- 83,573 hotel bookings, 11 columns (10 features + target `is_canceled`)
- Features: `country`, `market_segment`, `previous_cancellations`, `booking_changes`, `deposit_type`, `days_in_waiting_list`, `customer_type`, `reserved_room_type`, `required_car_parking_spaces`, `total_of_special_requests`
- Target distribution: 63.2% not canceled, 36.8% canceled (mild class imbalance)

## Methodology

1. **Data Cleaning** — imputed missing `country` values (0.4% of rows) as `'Unknown'`; checked duplicate rows (reported, not dropped, since no unique booking ID exists to confirm true duplicates).
2. **Feature Engineering** — grouped `country`'s 162 categories into a Top-10 + "Other" bucket (84.6% coverage) via a custom, leakage-safe scikit-learn transformer (fit on training data only); One-Hot Encoding for all categoricals; `StandardScaler` for numeric features, applied uniformly across all models within a single `ColumnTransformer` + `Pipeline`.
3. **Model Benchmarking** — compared Logistic Regression, Decision Tree, Random Forest, and XGBoost via 5-fold Stratified Cross-Validation.
4. **Evaluation Metric** — **F0.5-score** as the primary metric (Precision-weighted, matching the cost framing above), with Precision, Recall, and ROC-AUC as supporting metrics.
5. **Hyperparameter Tuning** — GridSearchCV on the winning model (XGBoost), tuning `n_estimators`, `max_depth`, `learning_rate`, and `scale_pos_weight`.
6. **Class Imbalance** — handled via built-in class-weighting (`scale_pos_weight`), not oversampling (SMOTE was deliberately skipped — mild imbalance, and oversampling would conflict with the precision-leaning objective).

## Results

| Model | F0.5 | Precision | Recall | ROC-AUC |
|---|---|---|---|---|
| **XGBoost** | **0.755** | 0.774 | 0.687 | 0.893 |
| Random Forest | 0.745 | 0.758 | 0.698 | 0.887 |
| Decision Tree | 0.745 | 0.757 | 0.702 | 0.881 |
| Logistic Regression | 0.728 | 0.795 | 0.545 | 0.863 |

**Winning model:** XGBoost, tuned via GridSearchCV (`n_estimators=100, max_depth=5, learning_rate=0.1, scale_pos_weight=1`).

**Final test-set performance:** F0.5 = 0.762, Precision = 0.793, Recall = 0.660, ROC-AUC = 0.890

**Top features (by aggregated importance):** `deposit_type`, `market_segment`, `country`, `required_car_parking_spaces`

**Business impact:** using estimated industry-benchmark costs ($170 per False Negative, $340 per False Positive), the tuned model reduces estimated cost by **31.4% ($329,120)** compared to a no-model baseline, on the 16,715-row test set.

## Tech Stack

- Python, pandas, NumPy
- scikit-learn (Pipeline, ColumnTransformer, GridSearchCV, custom transformers)
- XGBoost
- matplotlib, seaborn

## Limitations

- No booking date, lead time, or seasonality features available — the model can't capture time-based cancellation drivers.
- No room price/ADR data — the model can't weigh a low-value vs. high-value booking's cancellation differently.
- Cost estimates ($170/$340) are industry rule-of-thumb figures, not this hotel's actual costs.
- Single train/test split for final evaluation (not nested cross-validation); tuning grid kept intentionally small for a ~10-minute compute budget.

## Author

Emir Abdallah

## Presentation Video (in Bahasa Indonesia)
[Watch the video presentation here](https://drive.google.com/file/d/1MjrGGPCig70bBmK9GFwrHeV5Z4J2NsYv/view?usp=drive_link)
