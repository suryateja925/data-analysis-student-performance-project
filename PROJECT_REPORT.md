# Student Performance Analysis Report

## Dataset

Source: [Kaggle - Students Performance in Exams](https://www.kaggle.com/datasets/spscientist/students-performance-in-exams)

The dataset contains exam performance records for 1,000 students. It includes demographic and background variables along with math, reading, and writing scores.

## Columns Used

- gender
- race/ethnicity
- parental level of education
- lunch
- test preparation course
- math score
- reading score
- writing score

## Feature Engineering

Created additional columns:

- `average score`: mean of math, reading, and writing scores
- `total score`: total of all three subject scores
- `pass status`: Pass if average score is at least 50, otherwise Fail
- `performance level`: Needs Improvement, Average, Good, or Excellent

## Key Findings

- Total students analyzed: 1,000
- Overall average score: 67.77
- Overall pass rate: 89.70%
- Highest average subject: reading score, 69.17
- Best parental education group: master's degree, 73.60 average score
- Students who completed test preparation scored higher on average: 72.67
- Students with standard lunch had a higher average score: 70.84

## Model Summary

A baseline Random Forest classifier was trained to predict `pass status` using only categorical student background features.

- Model: RandomForestClassifier
- Accuracy: 0.875
- Target: pass status
- Features: gender, race/ethnicity, parental education, lunch, test preparation

The model performs well for the majority Pass class, but it is weaker at identifying Fail cases because the dataset is imbalanced. This is a useful discussion point for future improvement.

## Recommendations

- Encourage test preparation course completion.
- Provide additional support for students in lower performance groups.
- Investigate why lunch type is associated with performance differences.
- Improve the model with class balancing, additional features, and cross-validation.
