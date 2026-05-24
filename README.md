# Student Performance Analysis

A complete data analysis project using the Kaggle **Students Performance in Exams** dataset.

Dataset source: [Kaggle - Students Performance in Exams](https://www.kaggle.com/datasets/spscientist/students-performance-in-exams)

## Objective

Analyze how student exam performance is related to:

- gender
- race/ethnicity group
- parental level of education
- lunch type
- test preparation course completion
- math, reading, and writing scores

## Project Structure

```text
student-performance-analysis/
  data/
    raw/
      students_performance.csv
    processed/
      cleaned_student_performance.csv
  outputs/
    charts/
    insights_summary.txt
    model_metrics.txt
  src/
    download_data.py
    analyze_student_performance.py
  .gitignore
  README.md
  requirements.txt
```

## How To Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Download the Kaggle dataset:

```bash
python src/download_data.py
```

Run the complete analysis:

```bash
python src/analyze_student_performance.py
```

## Outputs

The analysis script generates:

- cleaned dataset in `data/processed/`
- EDA charts in `outputs/charts/`
- written insights in `outputs/insights_summary.txt`
- simple machine learning baseline metrics in `outputs/model_metrics.txt`

## Analysis Questions

- What is the overall performance distribution?
- Which subject has the highest average score?
- Does test preparation affect student performance?
- How does lunch type relate to average score?
- Does parental education level show a performance pattern?
- Can we build a simple model to classify pass/fail status?

## Key Techniques Used

- data cleaning
- feature engineering
- exploratory data analysis
- group-by aggregation
- data visualization
- correlation analysis
- baseline classification model

## Notes For GitHub

This project is ready to upload to GitHub. If you want to avoid uploading dataset files, keep the `data/` folder out of Git and let users run `src/download_data.py`.
