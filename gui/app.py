import tkinter as tk
from tkinter import messagebox
import pandas as pd
import joblib

model = joblib.load("../models/student_model.pkl")

def predict_result():

    try:

        attendance = float(attendance_entry.get())
        study_hours = float(study_entry.get())
        assignments = float(assign_entry.get())
        internal_marks = float(internal_entry.get())
        previous_marks = float(previous_entry.get())

        data = pd.DataFrame({
            "Attendance": [attendance],
            "Study_Hours": [study_hours],
            "Assignments": [assignments],
            "Internal_Marks": [internal_marks],
            "Previous_Sem_Marks": [previous_marks]
        })

        prediction = model.predict(data)

        if prediction[0] == 1:
            result_label.config(text="PASS")
        else:
            result_label.config(text="FAIL")

    except Exception as e:
        messagebox.showerror("Error", str(e))

root = tk.Tk()
root.title("Student Performance Prediction")
root.geometry("500x500")

tk.Label(root, text="Attendance").pack()
attendance_entry = tk.Entry(root)
attendance_entry.pack()

tk.Label(root, text="Study Hours").pack()
study_entry = tk.Entry(root)
study_entry.pack()

tk.Label(root, text="Assignments").pack()
assign_entry = tk.Entry(root)
assign_entry.pack()

tk.Label(root, text="Internal Marks").pack()
internal_entry = tk.Entry(root)
internal_entry.pack()

tk.Label(root, text="Previous Semester Marks").pack()
previous_entry = tk.Entry(root)
previous_entry.pack()

tk.Button(
    root,
    text="Predict",
    command=predict_result
).pack(pady=10)

result_label = tk.Label(
    root,
    text="Result",
    font=("Arial", 16)
)

result_label.pack()

root.mainloop()