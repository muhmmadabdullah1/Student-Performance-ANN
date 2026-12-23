# Assignment 1 — Student Performance Prediction Using ANN

This folder contains the completed Jupyter Notebook, results, sample predictions, and the saved best ANN model for the 300K Student Performance Prediction Dataset.

## Files

- `Assignment_1_Student_Performance_ANN.ipynb` — complete assignment notebook, including EDA, preprocessing, ANN architectures, activation/optimizer experiments, comparison, predictions, and conclusion.
- `RESULTS_SUMMARY.md` — concise results and conclusion.
- `requirements.txt` — Python dependencies.
- `outputs/model_comparison.csv` — experiment comparison table.
- `outputs/test_predictions_sample.csv` — first 1,000 test predictions.
- `outputs/best_ann_model.keras` — selected ANN model (Keras format).
- `outputs/preprocessor.joblib` and `outputs/target_scaler.joblib` — preprocessing objects used by the saved model.
- `outputs/*_loss_curves.png`, `outputs/actual_vs_predicted.png` — figures.

## Dataset

Download the dataset from Kaggle:
https://www.kaggle.com/datasets/rhythmghai/300k-student-performance-prediction-dataset

The source CSV is about 92.5 MB, so it is intentionally not copied into this submission folder. Put the downloaded CSV in `data/` beside the notebook, attach it in Colab/Kaggle, or set `DATASET_PATH` in the first data-loading cell.

**Target column note:** The assignment brief calls the target `Final Grade`, but the uploaded CSV names it `final_grade`. The notebook resolves this case-insensitively and treats it as a numeric regression target.

**Leakage prevention:** `student_id` is excluded as an identifier. `grade_category` and `pass_fail` are excluded because they are labels derived from the final grade.

## Run the notebook

1. Open the notebook in Google Colab or Jupyter.
2. Download and attach the Kaggle dataset CSV.
3. Install dependencies from `requirements.txt` if needed.
4. Set `DATASET_PATH` if automatic discovery does not find the CSV.
5. Run all cells from top to bottom. The notebook contains the executed experiment results; set `RERUN_EXPERIMENTS = True` to train the comparison models again, and `RERUN_FINAL_MODEL = True` to retrain the selected model.

For a full-data hyperparameter sweep, set `SWEEP_TRAIN_LIMIT = None`; a GPU runtime is recommended. The saved final model was trained on the full 195,000-row training partition.

## Measured final test result

- MAE: 4.0753
- RMSE: 5.1098
- R²: 0.8242

See `RESULTS_SUMMARY.md` for the complete comparison and runtime disclosure.
