import streamlit as st
from streamlit_option_menu import option_menu
import pandas as pd
import random
import os
import time
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

# Set modern page configuration
st.set_page_config(page_title="Student Performance Predictor", page_icon="graduation-cap", layout="wide", initial_sidebar_state="collapsed")

# Custom UI styles for an Advanced, Modern Light Mode with Hover Effects
st.markdown("""
    <style>
    /* Override default Streamlit width to make it exactly 1200px and perfectly centered */
    .block-container, [data-testid="stMainBlockContainer"] {
        max-width: 1200px !important;
        padding-top: 2rem !important;
        margin: 0 auto !important;
        float: none !important;
    }

    /* Hide the default Streamlit header and footer for a cleaner look */
    #MainMenu {visibility: hidden;}
    header {visibility: hidden;}
    footer {visibility: hidden;}

    /* Modern Real Button with Hover */
    .stButton > button {
        background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 14px 28px;
        font-weight: 600;
        font-size: 16px;
        letter-spacing: 0.5px;
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.25);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        width: 100%;
        height: auto;
    }
    
    .stButton > button:hover {
        transform: translateY(-3px);
        box-shadow: 0 12px 20px -4px rgba(37, 99, 235, 0.4);
        color: white;
        border: none;
    }
    
    .stButton > button:active {
        transform: translateY(1px);
        box-shadow: 0 2px 4px -1px rgba(37, 99, 235, 0.2);
    }

    /* Content Cards */
    div[data-testid="stVerticalBlock"] > div[style*="flex-direction: column"] > div[data-testid="stVerticalBlock"] {
        background-color: #ffffff;
        padding: 24px;
        border-radius: 16px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.04);
        border: 1px solid #f1f5f9;
        margin-bottom: 20px;
    }
    
    /* Typography tweaks */
    h1, h2, h3 {
        color: #0f172a;
        font-weight: 700;
    }
    </style>
""", unsafe_allow_html=True)

st.title("Student Performance Predictor")
st.markdown("<p style='color:#64748b; font-size:18px;'>A modern dashboard to generate data, analyze features, train models, and predict student outcomes.</p>", unsafe_allow_html=True)

DATA_PATH = "data/students.csv"
MODEL_PATH = "models/student_model.pkl"

def generate_data():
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

    df = pd.DataFrame(final_data, columns=["Student_ID", "Attendance", "Study_Hours", "Assignments", "Internal_Marks", "Previous_Sem_Marks", "Result"])
    os.makedirs("data", exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    return df

def safe_load_data():
    try:
        return pd.read_csv(DATA_PATH)
    except Exception as e:
        st.error("⚠️ The dataset file is corrupted or unreadable. Please go to the 'Dataset' tab and generate or upload a new dataset to fix this.")
        st.stop()

# Create Top Navigation Menu using streamlit-option-menu
selected = option_menu(
    menu_title=None, 
    options=["Dataset", "Analysis", "Model Training", "Prediction"],
    icons=["database", "bar-chart-fill", "cpu", "magic"],
    default_index=0,
    orientation="horizontal",
    styles={
        "container": {"padding": "0!important", "background-color": "#ffffff", "border-radius": "16px", "box-shadow": "0 4px 20px rgba(0,0,0,0.04)", "border": "1px solid #f1f5f9", "margin-bottom": "30px"},
        "icon": {"color": "#64748b", "font-size": "18px"},
        "nav-link": {"font-size": "16px", "text-align": "center", "margin": "0px", "--hover-color": "#f8fafc", "color": "#64748b", "font-weight": "600", "padding": "16px 20px"},
        "nav-link-selected": {"background-color": "#3b82f6", "color": "white", "border-radius": "12px", "box-shadow": "0 4px 12px rgba(59, 130, 246, 0.3)"},
    }
)

if selected == "Dataset":
    st.header("Dataset Management")
    st.write("View the current dataset, generate a new random set, or upload your own custom dataset.")
    
    tab_gen, tab_up = st.tabs(["🔄 Generate Dataset", "📁 Upload Custom Dataset"])
    
    with tab_gen:
        st.write("Generate a new set of 500 random student records based on predefined constraints.")
        if st.button("Generate New Dataset"):
            with st.spinner("Generating data..."):
                df = generate_data()
            st.success("Successfully generated 500 student records!")
            
    with tab_up:
        st.info(
            "ℹ️ **Upload Guidelines:** Your dataset must be a `.csv` file containing exactly the following 7 columns:\n\n"
            "`Student_ID` | `Attendance` | `Study_Hours` | `Assignments` | `Internal_Marks` | `Previous_Sem_Marks` | `Result`\n\n"
            "*(For the machine learning models to classify correctly, the 'Result' column must contain only 'Pass' or 'Fail')*"
        )
        
        uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
        if uploaded_file is not None:
            try:
                uploaded_df = pd.read_csv(uploaded_file)
                required_cols = ["Student_ID", "Attendance", "Study_Hours", "Assignments", "Internal_Marks", "Previous_Sem_Marks", "Result"]
                
                # Check if all required columns exist
                if all(col in uploaded_df.columns for col in required_cols):
                    os.makedirs("data", exist_ok=True)
                    uploaded_df.to_csv(DATA_PATH, index=False)
                    st.success("✅ Custom dataset uploaded and saved successfully! You can now analyze and train on it.")
                else:
                    st.error("❌ Error: The uploaded CSV is missing required columns or they are named incorrectly. Please check the dataset requirements.")
            except Exception as e:
                st.error(f"Error reading file: {e}")

    st.markdown("---")
    if os.path.exists(DATA_PATH):
        df = safe_load_data()
        st.write("### Current Dataset Overview")
        st.dataframe(df, width=1200)
    else:
        st.warning("No dataset found. Please generate or upload one.")

elif selected == "Analysis":
    st.header("Exploratory Data Analysis (EDA)")
    st.write("Understand the data flow and generate visualizations.")
    
    if os.path.exists(DATA_PATH):
        df = safe_load_data()
        
        if st.button("✨ Generate & Save New Visualizations"):
            with st.spinner("Generating graphs and replacing old images in the 'results' folder..."):
                st.markdown("<br>", unsafe_allow_html=True)
                col1, col2 = st.columns(2)
                
                # Ensure the results directory exists to save images
                os.makedirs("results", exist_ok=True)
                
                with col1:
                    st.subheader("Attendance Distribution")
                    fig, ax = plt.subplots(figsize=(6, 4))
                    ax.hist(df["Attendance"], bins=5, color='#3b82f6', edgecolor='white')
                    ax.set_xlabel("Attendance (%)")
                    ax.set_ylabel("Number of Students")
                    ax.spines['top'].set_visible(False)
                    ax.spines['right'].set_visible(False)
                    fig.savefig("results/attendance_distribution.png", bbox_inches='tight')
                    st.pyplot(fig)
                    
                with col2:
                    st.subheader("Pass vs Fail Count")
                    fig, ax = plt.subplots(figsize=(6, 4))
                    sns.countplot(x="Result", data=df, ax=ax, hue="Result", palette="Set2", legend=False)
                    ax.spines['top'].set_visible(False)
                    ax.spines['right'].set_visible(False)
                    fig.savefig("results/pass_fail.png", bbox_inches='tight')
                    st.pyplot(fig)
                    
                st.markdown("---")
                st.subheader("Correlation Heatmap")
                numeric_cols = df.drop(columns=["Result", "Student_ID"]).columns.tolist()
                fig, ax = plt.subplots(figsize=(10, 6))
                sns.heatmap(df[numeric_cols].corr(), annot=True, cmap="Blues", fmt=".2f", ax=ax, linewidths=1)
                fig.savefig("results/correlation_heatmap.png", bbox_inches='tight')
                st.pyplot(fig)
                
                st.success("✅ New visualizations successfully generated and saved! The old images in the 'results' folder have been replaced.")
                
        # Display the exact time the dataset was updated at the bottom
        import time
        last_modified = time.ctime(os.path.getmtime(DATA_PATH))
        st.markdown("<br>", unsafe_allow_html=True)
        st.caption(f"🔄 **Currently analyzing data updated on:** {last_modified}")
            
    else:
        st.warning("No dataset found. Please generate one first in the 'Dataset' tab.")

elif selected == "Model Training":
    st.header("Model Training Flow")
    st.write("Observe how the models are trained and compare their performance.")
    
    if os.path.exists(DATA_PATH):
        if st.button("Train Machine Learning Models"):
            
            # Cool animation elements
            status_text = st.empty()
            progress_bar = st.progress(0)
            
            status_text.info("⏳ Loading dataset and initializing models...")
            time.sleep(0.5)
            
            df = safe_load_data()
            encoder = LabelEncoder()
            df["Result"] = encoder.fit_transform(df["Result"])  # Fail -> 0, Pass -> 1
            
            X = df.drop(["Student_ID", "Result"], axis=1)
            y = df["Result"]
            
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            
            models = {
                "Logistic Regression": LogisticRegression(max_iter=1000),
                "Decision Tree": DecisionTreeClassifier(),
                "Random Forest": RandomForestClassifier(),
                "KNN": KNeighborsClassifier()
            }
            
            best_model = None
            best_accuracy = 0
            best_name = ""
            
            results = []
            total_models = len(models)
            
            for i, (name, model) in enumerate(models.items()):
                # Dynamic text update
                status_text.info(f"⚙️ Training **{name}**...")
                
                # Artificial delay to make the animation visible to the user
                time.sleep(0.8)
                
                model.fit(X_train, y_train)
                accuracy = model.score(X_test, y_test)
                results.append({"Model Name": name, "Accuracy Score": f"{accuracy:.4f}"})
                
                if accuracy > best_accuracy:
                    best_accuracy = accuracy
                    best_model = model
                    best_name = name
                
                # Smooth progress bar update
                progress_bar.progress((i + 1) / total_models)
            
            status_text.success("✅ Training complete! Identifying the best model...")
            time.sleep(0.5)
            
            os.makedirs("models", exist_ok=True)
            joblib.dump(best_model, MODEL_PATH)
            
            # Clear animation elements
            status_text.empty()
            progress_bar.empty()
            
            st.markdown("### Training Results")
            results_df = pd.DataFrame(results)
            
            st.dataframe(results_df, width=800)
            
            st.success(f"**{best_name}** performed the best with an accuracy of **{best_accuracy:.4f}**!")
            st.info("The best model has been saved automatically for making predictions.")
            
            # Trigger celebration animation
            st.balloons()
    else:
        st.warning("No dataset found. Please generate one first.")

elif selected == "Prediction":
    st.header("Student Performance Prediction")
    st.write("Enter values with enforced ranges to predict whether the student will Pass or Fail.")
    
    if os.path.exists(MODEL_PATH) and os.path.exists(DATA_PATH):
        model = joblib.load(MODEL_PATH)
        
        with st.container():
            st.markdown("### Student Details")
            
            col1, col2 = st.columns(2)
            with col1:
                attendance = st.slider("Attendance (%) (Dataset Min: 10%)", min_value=0, max_value=100, value=75, step=1, help="Realistic dataset minimum is roughly 10%.")
                study_hours = st.slider("Study Hours (per day) (Dataset Min: 0)", min_value=0, max_value=24, value=4, step=1, help="Realistic dataset minimum is roughly 0 hours.")
                assignments = st.slider("Assignments Score (Dataset Min: 10)", min_value=0, max_value=100, value=70, step=1, help="Realistic dataset minimum is roughly 10.")
                
            with col2:
                internal_marks = st.number_input("Internal Marks (0-100) (Dataset Min: 10)", min_value=0, max_value=100, value=75, step=1, help="Realistic dataset minimum is roughly 10.")
                previous_marks = st.number_input("Previous Semester Marks (0-100) (Dataset Min: 10)", min_value=0, max_value=100, value=80, step=1, help="Realistic dataset minimum is roughly 10.")
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            if st.button("Predict Result"):
                data = pd.DataFrame({
                    "Attendance": [attendance],
                    "Study_Hours": [study_hours],
                    "Assignments": [assignments],
                    "Internal_Marks": [internal_marks],
                    "Previous_Sem_Marks": [previous_marks]
                })
                
                prediction = model.predict(data)
                
                # Calculate estimated score based on generation formula
                user_score = (
                    attendance * 0.20 +
                    study_hours * 5 +
                    assignments * 0.20 +
                    internal_marks * 0.30 +
                    previous_marks * 0.30
                )
                
                # Calculate rank among dataset
                df = safe_load_data()
                df["Calculated_Score"] = (
                    df["Attendance"] * 0.20 +
                    df["Study_Hours"] * 5 +
                    df["Assignments"] * 0.20 +
                    df["Internal_Marks"] * 0.30 +
                    df["Previous_Sem_Marks"] * 0.30
                )
                
                # Count how many students have a score higher than the user
                higher_scores = (df["Calculated_Score"] > user_score).sum()
                total_students = len(df) + 1  # +1 to include the current user
                rank = higher_scores + 1
                
                # Determine specific grade category
                if user_score >= 85:
                    grade = "Excellent 🌟"
                elif user_score >= 70:
                    grade = "Good 👍"
                elif user_score >= 60:
                    grade = "Average 😐"
                else:
                    grade = "Poor 🚨"

                st.markdown("---")
                if prediction[0] == 1:
                    st.success(f"### 🎉 Prediction: The student will **PASS** ({grade})")
                else:
                    st.error(f"### 😞 Prediction: The student will **FAIL** ({grade})")
                
                # Display score and rank
                col1, col2 = st.columns(2)
                with col1:
                    st.metric(label="Estimated Overall Score", value=f"{user_score:.1f} / 100", delta=f"{user_score - 60:.1f} from passing" if user_score >= 60 else f"{user_score - 60:.1f} to pass", delta_color="normal" if user_score >= 60 else "inverse")
                with col2:
                    st.metric(label="Student Ranking", value=f"#{rank}", delta=f"Top {(rank/total_students)*100:.1f}% of class", delta_color="off")
                    
    else:
        st.warning("No trained model or dataset found. Please generate data and train the model first.")
