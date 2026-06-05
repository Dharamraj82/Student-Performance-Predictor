import pandas as pd
import random
import os

print("Generating realistic student dataset...")

raw_data = []

# Excellent (20% -> 100 students)
for _ in range(100):
    raw_data.append([random.randint(85, 100), random.randint(5, 8), random.randint(80, 100), random.randint(80, 100), random.randint(80, 100)])
    
# Good (30% -> 150 students)
for _ in range(150):
    raw_data.append([random.randint(70, 90), random.randint(4, 6), random.randint(65, 85), random.randint(65, 85), random.randint(65, 85)])
    
# Average (30% -> 150 students)
for _ in range(150):
    raw_data.append([random.randint(50, 75), random.randint(2, 4), random.randint(45, 70), random.randint(45, 70), random.randint(45, 70)])
    
# Weak (20% -> 100 students)
for _ in range(100):
    raw_data.append([random.randint(10, 55), random.randint(0, 2), random.randint(10, 45), random.randint(10, 45), random.randint(10, 45)])
    
# Shuffle to ensure random distribution in the CSV
random.shuffle(raw_data)

final_data = []
for i, row in enumerate(raw_data):
    att, study, assign, int_marks, prev = row
    score = (att * 0.20 + study * 5 + assign * 0.20 + int_marks * 0.30 + prev * 0.30)
    result = "Pass" if score >= 60 else "Fail"
    final_data.append([i + 1, att, study, assign, int_marks, prev, result])

df = pd.DataFrame(
    final_data,
    columns=["Student_ID", "Attendance", "Study_Hours", "Assignments", "Internal_Marks", "Previous_Sem_Marks", "Result"]
)

# Support running from both src/ and root directory
save_dir = "../data" if os.path.basename(os.getcwd()) == "src" else "data"
os.makedirs(save_dir, exist_ok=True)
df.to_csv(f"{save_dir}/students.csv", index=False)

print("Realistic student dataset generated successfully!")
print("\nPass vs Fail Distribution:")
print(df["Result"].value_counts())