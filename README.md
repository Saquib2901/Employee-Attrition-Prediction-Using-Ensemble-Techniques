# Employee Attrition Prediction Using Ensemble Techniques

## 1. Project Overview

This project compares four tree-based classifiers to predict whether an employee leaves an organisation. Gradient Boosting is the primary model. Random Forest, AdaBoost and XGBoost provide comparisons.

The [executed notebook](Employee_Attrition_Ensemble.ipynb) includes exploratory charts, model tuning, test results and an analysis of missed departures and false alarms.

## 2. Problem Statement

Employee turnover can increase recruitment and training costs. The goal is to identify patterns that could inform voluntary staff surveys and retention planning. Only 16.12% of employees in the dataset left, so a classifier can achieve high accuracy while missing most departures.

## 3. Dataset Description

The supplied HR dataset contains **1,470 employees and 35 columns** with no missing values. The target is `Attrition`. There are 237 Yes labels (1) and 1,233 No labels (0).

| Group | Features |
| --- | --- |
| Demographics | Age, Gender, MaritalStatus, Education, EducationField, DistanceFromHome |
| Work profile | Department, JobRole, JobLevel, JobInvolvement, OverTime, BusinessTravel |
| Experience | TotalWorkingYears, YearsAtCompany, YearsInCurrentRole, YearsSinceLastPromotion, YearsWithCurrManager, NumCompaniesWorked, TrainingTimesLastYear |
| Satisfaction | EnvironmentSatisfaction, JobSatisfaction, RelationshipSatisfaction, WorkLifeBalance |
| Compensation and performance | MonthlyIncome, DailyRate, HourlyRate, MonthlyRate, PercentSalaryHike, PerformanceRating, StockOptionLevel |
| Excluded fields | EmployeeCount, StandardHours and Over18 are constant. EmployeeNumber is a unique identifier. |

## 4. Concepts Used

- Supervised binary classification and class imbalance
- Exploratory data analysis and feature preprocessing
- Bagging, sequential boosting and regularisation
- Stratified cross-validation and hyperparameter tuning
- Decision thresholds, confusion matrices and permutation importance

## 5. Algorithms Used

| Classifier | How it works |
| --- | --- |
| Gradient Boosting | Adds shallow trees to correct errors in the current model's scores. |
| Random Forest | Averages predictions across trees built from resampled observations and random subsets of features. |
| AdaBoost | Gives previously misclassified examples more weight in later rounds. |
| XGBoost | Uses regularised gradient boosting to control tree complexity. |

## 6. Implementation Workflow

1. Check the CSV for missing cells, duplicate rows, constant columns and unique employee IDs.
2. Remove the four excluded fields and encode the target.
3. Use a stratified split with seed 42 for training (882), validation (294) and testing (294).
4. Explore the training data by age, income, tenure, department, overtime and satisfaction.
5. Standardise numeric features and one-hot encode seven categorical fields inside each training pipeline.
6. Compare four settings per classifier using three-fold cross-validation and average precision.
7. Choose each classifier's threshold using validation F1, then select the model with the highest validation F1.
8. Evaluate all models at 0.50 and at their validation thresholds on the untouched test set.
9. Examine which features affect Gradient Boosting predictions using permutation importance.

## 7. Evaluation Metrics

Accuracy measures the share of correct predictions. Precision measures the share of flagged employees who left. Recall measures the share of actual departures detected. F1 combines precision and recall. ROC-AUC measures how well scores rank employees who left above those who stayed.

### Test results at the standard 0.50 threshold

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gradient Boosting | 86.05% | 68.75% | 23.40% | 0.3492 | 0.7774 |
| Random Forest | 84.69% | 62.50% | 10.64% | 0.1818 | 0.7848 |
| AdaBoost | 87.41% | 77.78% | 29.79% | 0.4308 | 0.7703 |
| XGBoost | 85.37% | 66.67% | 17.02% | 0.2712 | 0.7837 |

### Test results at thresholds chosen on validation data

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gradient Boosting | 0.34 | 84.01% | 50.00% | 34.04% | 0.4051 | 0.7774 |
| Random Forest | 0.30 | 83.67% | 48.89% | 46.81% | **0.4783** | 0.7848 |
| AdaBoost | 0.47 | 79.59% | 38.60% | 46.81% | 0.4231 | 0.7703 |
| XGBoost | 0.39 | 86.05% | 65.00% | 27.66% | 0.3881 | 0.7837 |

Gradient Boosting led on validation F1 (0.6047). Random Forest had the highest test F1 at the adjusted thresholds. With just 47 test departures, the rankings may change across splits.

## 8. Tech Stack

| Purpose | Tools |
| --- | --- |
| Language and environment | Python, Jupyter Notebook, Google Colab |
| Data analysis | pandas, NumPy |
| Visualisation | Matplotlib, Seaborn |
| Machine learning | scikit-learn, XGBoost |

## 9. Installation and Usage

### Google Colab

1. Download the notebook and open [Google Colab](https://colab.research.google.com/).
2. Select **File → Upload notebook** and choose the notebook.
3. Select **Runtime → Run all**.
4. When prompted, upload your authorised copy of `HR_Employee_Attrition (1)(1).csv`. No Google Drive mount is needed.
5. Review the comparison tables in Section 8 and the interpretation in Section 10.

### Local Jupyter Notebook

Place the CSV beside the notebook. Open a terminal in that folder and run the following commands.

```bash
python -m pip install jupyter pandas numpy matplotlib seaborn "scikit-learn>=1.2" xgboost
jupyter notebook Employee_Attrition_Ensemble.ipynb
```

Run the cells in order. The notebook accepts a single CSV with Attrition in its filename or the exact filename shown above.

## 10. Project Structure

| File | Purpose |
| --- | --- |
| README.md | Project documentation and results |
| Employee_Attrition_Ensemble.ipynb | Executed notebook with code, charts and metrics |
| HR_Employee_Attrition (1)(1).csv | Required local input, supplied separately |

## 11. Future Improvements

- Repeat the evaluation across several splits and a later employee cohort.
- Compare class weighting with threshold adjustment.
- Check whether false alarm and missed departure rates differ across demographic groups.

## 12. Conclusion

Lowering the Gradient Boosting threshold from 0.50 to 0.34 detected five additional departures but produced eleven additional false alarms. Even at the adjusted threshold, it missed 31 of 47 departures.

Overtime, number of companies worked for and stock option level had the largest permutation importance for Gradient Boosting. These associations cannot establish why someone left. The dataset gives no prediction horizon, and the results do not support individual employment decisions.
