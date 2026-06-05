import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("../data/students.csv")

# -----------------------------
# 1. Attendance Distribution
# -----------------------------
plt.figure(figsize=(8, 5))
plt.hist(df["Attendance"], bins=5)
plt.title("Attendance Distribution")
plt.xlabel("Attendance")
plt.ylabel("Number of Students")
plt.savefig("../results/attendance_distribution.png")
plt.show()

# -----------------------------
# 2. Pass / Fail Count
# -----------------------------
plt.figure(figsize=(6, 4))
sns.countplot(x="Result", data=df)
plt.title("Pass vs Fail")
plt.savefig("../results/pass_fail.png")
plt.show()

# -----------------------------
# 3. Correlation Heatmap
# -----------------------------
numeric_df = df.drop(columns=["Result"])

plt.figure(figsize=(8, 6))
sns.heatmap(numeric_df.corr(), annot=True)
plt.title("Correlation Heatmap")
plt.savefig("../results/correlation_heatmap.png")
plt.show()