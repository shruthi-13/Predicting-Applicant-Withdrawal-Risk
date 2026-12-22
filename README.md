# Predicting Applicant Withdrawal Risk — Teach For America

**Tools:** R · C5.0 Decision Trees · KNN · Naive Bayes · SVM · Artificial Neural Networks · Machine Learning  
**Domain:** Education Analytics · Admissions Strategy · Predictive Analytics  
**Project Date:** December 2024  
**Course:** MAX 522 / MSC 615 — Predictive Analytics

---

## Project Overview

This project uses predictive analytics and machine learning to identify patterns associated with applicant withdrawal during the Teach For America admissions process.

The objective was to understand which applicant, application-timing, academic, and engagement factors were associated with completing or withdrawing from the admissions process. The analysis compares multiple classification models and explores how class-balancing techniques affect predictive performance.

The project demonstrates how predictive analytics can support more informed recruitment planning and help prioritize applicant engagement efforts.

## Business Problem

Applicant withdrawal during an admissions process can result in additional recruitment effort, inefficient resource allocation, and missed opportunities to engage prospective candidates.

The key business questions were:

- Can applicant withdrawal patterns be identified using historical application data?
- Which application and engagement factors are associated with completion or withdrawal?
- How do different machine learning models perform when predicting applicant outcomes?
- Does balancing the target classes improve the models' ability to identify withdrawals?

## Dataset Overview

The dataset contained **74,839 applicant records**.

The target variable was `Completed Admissions Process`:

- `1` — Completed the admissions process
- `0` — Withdrew from the admissions process

The dataset included:

- Academic information, including GPA, major, and minor
- Application timeline information
- Event attendance
- Demographic information
- Previously quantified essay sentiment scores

Original target distribution:

| Applicant Outcome | Records | Percentage |
|---|---:|---:|
| Completed | 60,429 | 81% |
| Withdrew | 14,410 | 19% |
| **Total** | **74,839** | **100%** |

The original dataset was imbalanced, with significantly more completed applications than withdrawals.

## Tools & Technologies

- **R:** Data preparation, feature engineering, model development, and evaluation
- **Caret:** Model training and cross-validation
- **C5.0:** Decision tree classification
- **KNN:** Nearest-neighbor classification
- **Naive Bayes:** Probabilistic classification
- **SVM:** Support Vector Machine
- **ANN:** Artificial Neural Networks
- **Data Visualization & Analysis:** Exploratory analysis and model comparison

## Analytical Workflow

1. **Data Preparation:** Reviewed applicant records, handled missing values, and prepared categorical and numerical variables.
2. **Exploratory Data Analysis:** Examined applicant characteristics, academic information, application timelines, and outcome distributions.
3. **Feature Engineering:** Created application timing indicators and additional variables to capture applicant behavior.
4. **Class Balancing:** Compared downsampling and upsampling approaches to address target-class imbalance.
5. **Model Development:** Trained five classification algorithms using R.
6. **Model Evaluation:** Compared model performance using accuracy, sensitivity, specificity, precision, balanced accuracy, and Kappa.

## Feature Engineering

Created additional variables to better understand application behavior and timing:

| Feature | Description |
|---|---|
| `days_signup_to_start` | Days between signing up and starting the application |
| `days_start_to_submit` | Days between starting and submitting the application |
| `days_signup_to_submit` | Total days between signup and submission |
| `days_before_deadline` | Number of days before the application deadline when submitted |
| `submitted_early` | Indicates whether an application was submitted more than 7 days before the deadline |
| `quick_starter` | Indicates whether the applicant started within 1 day of signup |
| `quick_completer` | Indicates whether the applicant submitted within 7 days of starting |
| `signup_month` | Month of applicant signup |
| `signup_year` | Year of applicant signup |
| `submit_month` | Month of application submission |

Essay sentiment scores were already available in the dataset and were converted into positive and negative categories for analysis.

High-cardinality categorical variables, including majors and universities, were simplified by retaining the top 20 categories and grouping the remaining categories as "Other."

## Class Balancing

The original dataset had an 81% completed and 19% withdrawn distribution.

Two sampling approaches were explored:

- **Downsampling:** Retained all 14,410 withdrawal records and randomly selected 14,410 completed records.
- **Upsampling:** Retained all 60,429 completed records and increased the withdrawal class through random sampling with replacement.

These approaches were used to examine how class distribution affected model performance.

## Predictive Modeling

Five machine learning algorithms were developed and evaluated:

1. C5.0 Decision Tree
2. K-Nearest Neighbors (KNN)
3. Naive Bayes
4. Support Vector Machine (SVM)
5. Artificial Neural Network (ANN)

The models were evaluated using accuracy, sensitivity, specificity, precision, balanced accuracy, and Kappa.

## Model Evaluation & Results

The C5.0 Decision Tree with upsampling achieved the strongest reported results among the evaluated models.

| Metric | C5.0 Decision Tree — Upsampling |
|---|---:|
| Accuracy | 94.1% |
| Sensitivity (Completed) | 90.9% |
| Specificity (Withdrawal) | 97.3% |
| Precision | 97.1% |
| Balanced Accuracy | 94.1% |
| Kappa | 0.882 |

**Important:** The target variable was coded as 1 = Completed and 0 = Withdrew. Therefore, specificity of 97.3% represents the model's ability to correctly identify applicants who withdrew. It should not be interpreted as withdrawal-class precision.

### Model Comparison — Upsampling

| Model | Accuracy | Balanced Accuracy |
|---|---:|---:|
| C5.0 Decision Tree | 94.1% | 94.1% |
| KNN | 75.5% | 75.5% |
| Naive Bayes | 50.2% | 50.1% |
| SVM | 62.6% | 62.6% |
| ANN | 68.1% | 68.1% |

The results showed that model performance varied considerably across algorithms. Naive Bayes performed poorly in identifying withdrawals, while the C5.0 Decision Tree achieved the strongest reported results.

## Key Findings

- The original dataset had a substantial class imbalance, making withdrawal prediction more challenging.
- Application timing variables provided useful indicators for understanding applicant progression.
- Comparing downsampling and upsampling demonstrated the importance of class distribution in classification tasks.
- The upsampled C5.0 Decision Tree achieved the strongest reported performance.
- Model performance should be evaluated across multiple metrics rather than accuracy alone.

## Business Recommendations

Based on the analysis, predictive analytics could support admissions teams by:

- Prioritizing applicant engagement and follow-up efforts.
- Monitoring application progress and submission timing.
- Identifying applicants who may benefit from additional guidance.
- Supporting recruitment resource planning through data-driven insights.

Predictions should be used as decision-support signals rather than as automatic decisions about applicants.

## Limitations & Responsible Use

- The reported model results require further validation on an untouched test dataset that reflects the original applicant distribution.
- The timing of resampling relative to the train-test split should be verified before interpreting the reported performance as generalizable.
- Demographic information and essay sentiment may introduce bias. Fairness testing and careful feature review are important before any real-world use.
- The project is an academic predictive analytics exercise, not a deployed admissions decision system.

## Repository Structure

```text
Predicting-Applicant-Withdrawal-Risk/
│
├── R-Scripts/
│   └── R source files
│
├── Reports/
│   └── Predictive Analytics Report
│
└── README.md
