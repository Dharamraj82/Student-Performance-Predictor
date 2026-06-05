import joblib
import pandas as pd

model = joblib.load("../models/student_model.pkl")

attendance = float(input("Attendance: "))
study_hours = float(input("Study Hours: "))
assignments = float(input("Assignments: "))
internal_marks = float(input("Internal Marks: "))
previous_marks = float(input("Previous Semester Marks: "))

data = pd.DataFrame({
    "Attendance": [attendance],
    "Study_Hours": [study_hours],
    "Assignments": [assignments],
    "Internal_Marks": [internal_marks],
    "Previous_Sem_Marks": [previous_marks]
})

prediction = model.predict(data)

if prediction[0] == 1:
    print("\nPrediction: PASS")
else:
    print("\nPrediction: FAIL")