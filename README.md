# Predicting Applicant Withdrawal Risk — Teach for America

**Tools:** R · C5.0 Decision Trees · NLP · Up-sampling · Machine Learning  
**Domain:** Education Analytics · Admissions Strategy  
**Date:** November – December 2025

---

## Business Problem

Teach for America's admissions process involves tens of thousands of applicants. A meaningful percentage withdraw before completing the process, wasting recruiter time and reducing cohort quality. The goal: build a predictive model to flag at-risk applicants early so admissions teams can intervene with targeted outreach.

---

## Dataset

- **74,000+ applicant records** across multiple admissions cycles
- **1,500+ candidate essay/written submissions** processed via NLP
- Features: demographic data, application stage, timing patterns, sentiment signals

---

## What I Built

### Predictive Model
- Benchmarked **10+ machine learning algorithms** in R
- Selected **C5.0 Decision Tree** as best-performing model based on interpretability + accuracy
- Applied **up-sampling** to handle class imbalance (withdrawals are minority class)

### NLP Feature Engineering
- Extracted **sentiment features** from 1,500+ written candidate submissions
- Quantified intent signals (commitment language, ambiguity markers) that traditional admissions metrics missed
- Merged NLP features with structured applicant data for a unified feature set

---

## Results

| Metric | Value |
|---|---|
| Model | C5.0 Decision Tree |
| Dataset Size | 74,000+ applicants |
| Algorithms Benchmarked | 10+ |
| NLP Submissions Processed | 1,500+ |
| Class Imbalance Handling | Up-sampling |

---

## Business Impact

- Enables **early identification** of at-risk applicants before they withdraw
- Supports **targeted recruiter interventions** — focus outreach where it matters most
- NLP sentiment features capture signals traditional metrics (GPA, stage completion) miss entirely
- Model outputs are interpretable via decision tree rules — actionable for non-technical admissions staff

---

## Skills Demonstrated

- Machine learning model selection and benchmarking in R
- NLP feature engineering from unstructured text
- Handling class imbalance with up-sampling techniques
- Translating model outputs into recruiter-facing intervention strategies
