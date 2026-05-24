from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "students_performance.csv"
CLEAN_DATA_PATH = BASE_DIR / "data" / "processed" / "cleaned_student_performance.csv"
CHARTS_DIR = BASE_DIR / "outputs" / "charts"
INSIGHTS_PATH = BASE_DIR / "outputs" / "insights_summary.txt"
MODEL_METRICS_PATH = BASE_DIR / "outputs" / "model_metrics.txt"

SCORE_COLUMNS = ["math score", "reading score", "writing score"]
CATEGORY_COLUMNS = [
    "gender",
    "race/ethnicity",
    "parental level of education",
    "lunch",
    "test preparation course",
]


def ensure_directories() -> None:
    for path in [CLEAN_DATA_PATH.parent, CHARTS_DIR, INSIGHTS_PATH.parent]:
        path.mkdir(parents=True, exist_ok=True)


def load_and_clean_data() -> pd.DataFrame:
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            "Dataset not found. Run `python src/download_data.py` before running analysis."
        )

    df = pd.read_csv(RAW_DATA_PATH)
    df.columns = [column.strip().lower() for column in df.columns]

    required_columns = CATEGORY_COLUMNS + SCORE_COLUMNS
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    df = df.drop_duplicates()
    df = df.dropna(subset=required_columns)

    for column in SCORE_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(subset=SCORE_COLUMNS)
    df = df[(df[SCORE_COLUMNS] >= 0).all(axis=1) & (df[SCORE_COLUMNS] <= 100).all(axis=1)]

    df["average score"] = df[SCORE_COLUMNS].mean(axis=1).round(2)
    df["total score"] = df[SCORE_COLUMNS].sum(axis=1)
    df["pass status"] = df["average score"].apply(lambda score: "Pass" if score >= 50 else "Fail")
    df["performance level"] = pd.cut(
        df["average score"],
        bins=[-1, 49, 69, 84, 100],
        labels=["Needs Improvement", "Average", "Good", "Excellent"],
    )

    df.to_csv(CLEAN_DATA_PATH, index=False)
    return df


def save_count_chart(df: pd.DataFrame, column: str, title: str, filename: str) -> None:
    plt.figure(figsize=(9, 5))
    order = df[column].value_counts().index
    sns.countplot(data=df, x=column, order=order, hue=column, palette="Set2", legend=False)
    plt.title(title)
    plt.xlabel(column.title())
    plt.ylabel("Number of Students")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / filename, dpi=160)
    plt.close()


def save_average_score_chart(df: pd.DataFrame, column: str, title: str, filename: str) -> None:
    summary = df.groupby(column)["average score"].mean().sort_values(ascending=False)
    plt.figure(figsize=(10, 5))
    sns.barplot(x=summary.index, y=summary.values, hue=summary.index, palette="Set3", legend=False)
    plt.title(title)
    plt.xlabel(column.title())
    plt.ylabel("Average Score")
    plt.ylim(0, 100)
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / filename, dpi=160)
    plt.close()


def create_charts(df: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(9, 5))
    sns.histplot(df["average score"], bins=20, kde=True, color="#4C78A8")
    plt.title("Distribution of Average Scores")
    plt.xlabel("Average Score")
    plt.ylabel("Number of Students")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "average_score_distribution.png", dpi=160)
    plt.close()

    subject_means = df[SCORE_COLUMNS].mean().sort_values(ascending=False)
    plt.figure(figsize=(8, 5))
    sns.barplot(x=subject_means.index, y=subject_means.values, hue=subject_means.index, palette="Set2", legend=False)
    plt.title("Average Score by Subject")
    plt.xlabel("Subject")
    plt.ylabel("Average Score")
    plt.ylim(0, 100)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "average_score_by_subject.png", dpi=160)
    plt.close()

    save_average_score_chart(
        df,
        "test preparation course",
        "Average Score by Test Preparation Course",
        "average_score_by_test_preparation.png",
    )
    save_average_score_chart(df, "lunch", "Average Score by Lunch Type", "average_score_by_lunch.png")
    save_average_score_chart(
        df,
        "parental level of education",
        "Average Score by Parental Education",
        "average_score_by_parental_education.png",
    )
    save_average_score_chart(df, "gender", "Average Score by Gender", "average_score_by_gender.png")

    save_count_chart(df, "performance level", "Student Performance Levels", "performance_level_counts.png")

    plt.figure(figsize=(7, 5))
    sns.heatmap(df[SCORE_COLUMNS + ["average score"]].corr(), annot=True, cmap="Blues", vmin=0, vmax=1)
    plt.title("Score Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "score_correlation_heatmap.png", dpi=160)
    plt.close()

    pass_rate = (df.groupby("test preparation course")["pass status"].apply(lambda x: (x == "Pass").mean() * 100))
    plt.figure(figsize=(8, 5))
    sns.barplot(x=pass_rate.index, y=pass_rate.values, hue=pass_rate.index, palette="Set2", legend=False)
    plt.title("Pass Rate by Test Preparation Course")
    plt.xlabel("Test Preparation Course")
    plt.ylabel("Pass Rate (%)")
    plt.ylim(0, 100)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "pass_rate_by_test_preparation.png", dpi=160)
    plt.close()


def write_insights(df: pd.DataFrame) -> None:
    subject_means = df[SCORE_COLUMNS].mean().sort_values(ascending=False)
    top_parent_education = df.groupby("parental level of education")["average score"].mean().sort_values(ascending=False)
    test_prep_summary = df.groupby("test preparation course")["average score"].mean().sort_values(ascending=False)
    lunch_summary = df.groupby("lunch")["average score"].mean().sort_values(ascending=False)
    pass_rate = (df["pass status"].eq("Pass").mean()) * 100

    insights = [
        "Student Performance Analysis - Insights Summary",
        "",
        f"Total students analyzed: {len(df)}",
        f"Overall average score: {df['average score'].mean():.2f}",
        f"Overall pass rate: {pass_rate:.2f}%",
        "",
        "Subject averages:",
        *[f"- {subject}: {score:.2f}" for subject, score in subject_means.items()],
        "",
        f"Highest average subject: {subject_means.index[0]} ({subject_means.iloc[0]:.2f})",
        f"Best parental education group: {top_parent_education.index[0]} ({top_parent_education.iloc[0]:.2f})",
        f"Best test preparation group: {test_prep_summary.index[0]} ({test_prep_summary.iloc[0]:.2f})",
        f"Best lunch group: {lunch_summary.index[0]} ({lunch_summary.iloc[0]:.2f})",
        "",
        "Recommendations:",
        "- Encourage students to complete test preparation courses.",
        "- Investigate support programs for students with lower average performance.",
        "- Use average score and pass status to identify students who may need academic help.",
    ]

    INSIGHTS_PATH.write_text("\n".join(insights), encoding="utf-8")


def train_baseline_model(df: pd.DataFrame) -> None:
    features = CATEGORY_COLUMNS
    target = "pass status"

    x = df[features]
    y = df[target]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    preprocessor = ColumnTransformer(
        transformers=[("categorical", OneHotEncoder(handle_unknown="ignore"), features)]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(n_estimators=200, random_state=42)),
        ]
    )

    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)
    matrix = confusion_matrix(y_test, predictions, labels=["Fail", "Pass"])
    report = classification_report(y_test, predictions)

    metrics = [
        "Student Pass/Fail Baseline Model",
        "",
        "Model: RandomForestClassifier",
        "Target: pass status",
        "Features: gender, race/ethnicity, parental education, lunch, test preparation",
        f"Accuracy: {accuracy:.3f}",
        "",
        "Confusion Matrix (labels: Fail, Pass):",
        str(matrix),
        "",
        "Classification Report:",
        report,
    ]

    MODEL_METRICS_PATH.write_text("\n".join(metrics), encoding="utf-8")


def main() -> None:
    ensure_directories()
    df = load_and_clean_data()
    create_charts(df)
    write_insights(df)
    train_baseline_model(df)
    print(f"Analysis complete. Outputs saved in: {BASE_DIR / 'outputs'}")


if __name__ == "__main__":
    main()
