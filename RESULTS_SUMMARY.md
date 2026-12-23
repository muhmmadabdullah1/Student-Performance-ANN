# Assignment 1 — Student Performance Prediction Using ANN

## Dataset profile

- Dataset file: `student_performance_prediction_dataset-2.csv`
- Rows and columns: **300,000 × 25**
- Actual target column: **`final_grade`** (the brief calls it `Final Grade`)
- Target range: **0.0–100.0**
- Target unique values: **299,986**; treated as a regression problem.
- Duplicate rows: **0**
- Missing cells: **65,090**; target missing values: **0**
- Highest missingness: `extracurriculars` (49,981) and `device_type` (15,105).

## Data preparation

`student_id` was removed as an identifier. `grade_category` and `pass_fail` were also excluded because they are grade-derived columns and would leak target information. This leaves 21 raw input features, which become 36 model inputs after one-hot encoding. Numeric features use median imputation and StandardScaler; categorical features use most-frequent imputation and one-hot encoding. Preprocessing was fitted on training data only.

The full dataset was split into 195,000 training rows, 45,000 validation rows, and 60,000 test rows. To make the three-model hyperparameter sweep practical in this CPU-only runtime, the sweep used a seeded sample of 3,000 training rows and 4,000 validation rows. The selected architecture/optimizer was then retrained on the full 195,000-row training split and evaluated on the untouched 60,000-row test set.

## ANN model comparison

| Model | Activation | Optimizer | Architecture | Max epochs | Epochs run | Batch size | Best validation loss | Test MAE | Test RMSE | Test R² |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Model 1 | Relu | Adam | 64-32 | 20 | 8 | 128 | 0.18749 | 4.4172 | 5.5404 | 0.7933 |
| Model 2 | Tanh | SGD | 128-64 | 50 | 4 | 64 | 0.16474 | 4.1639 | 5.2186 | 0.8166 |
| Model 3 | Sigmoid | RMSprop | 128-64-32 | 100 | 6 | 32 | 0.17248 | 4.1953 | 5.2856 | 0.8119 |


The lowest sweep validation loss was achieved by **Model 2** (Tanh + SGD, architecture 128-64).

## Final model — retrained on the complete training split

- Backend during this completed run: Keras 3 with PyTorch backend (`tensorflow` was not installed in the execution runtime). The notebook auto-selects TensorFlow as the Keras backend whenever TensorFlow is installed, such as in a standard Colab runtime.
- Architecture: **Tanh → 128 → 64 → Linear output**, with 0.15 dropout after each hidden layer.
- Optimizer: **SGD**, learning rate 0.01, momentum 0.9.
- Full training rows: **195,000**; validation rows: **45,000**; test rows: **60,000**.
- Full-data final fit: 3 epochs, batch size 2,048 (larger final-fit batch used to complete the 195,000-row refit efficiently in this CPU runtime).
- Final test MAE: **4.0753** grade points.
- Final test RMSE: **5.1098** grade points.
- Final test R²: **0.8242**.

## Conclusion

The Tanh + SGD ANN with hidden layers 128 and 64 had the lowest validation loss in the controlled three-model sweep. After selecting this configuration, it was retrained on the complete training split. The final model achieved an MAE of 4.08, an RMSE of 5.11, and an R² of 0.824 on 60,000 held-out test records. The positive R² indicates that the network explains a substantial share of test-set grade variance. Dropout and early stopping were used to reduce overfitting.

**Runtime limitation disclosure:** the hyperparameter sweep itself used 3,000 training rows and 4,000 validation rows because the execution machine was CPU-only. The final selected model was retrained on all 195,000 training rows. For a full-data sweep across every configuration, set `SWEEP_TRAIN_LIMIT = None` in the notebook and preferably use a TensorFlow GPU runtime.
