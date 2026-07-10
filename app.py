import streamlit as st
import pandas as pd
import plotly.express as px
import joblib

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------

st.set_page_config(
    page_title="AI Student Pass/Fail Prediction",
    page_icon="🎓",
    layout="wide"
)

# ---------------------------------------------------
# LOAD CSS
# ---------------------------------------------------

try:
    with open("style.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
except:
    pass

# ---------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------

model = joblib.load("student_passfail_model.pkl")
encoder = joblib.load("famsup_encoder.pkl")

# ---------------------------------------------------
# LOAD DATASET
# ---------------------------------------------------

df = pd.read_csv("student_data.csv")

# ---------------------------------------------------
# SIDEBAR
# ---------------------------------------------------

st.sidebar.title("🎓 AI Student Prediction")

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Home",
        "🎯 Prediction",
        "📊 Dashboard",
        "ℹ️ About"
    ]
)

# ===================================================
# HOME PAGE
# ===================================================

if page == "🏠 Home":

    st.title("🎓 AI Student Pass/Fail Prediction System")

    st.markdown("---")

    st.markdown("""
## Welcome

Predict whether a student is likely to **PASS** or **FAIL**
using Artificial Intelligence and Machine Learning.

### Technologies Used

- 🤖 Machine Learning
- 🐍 Python
- 🎈 Streamlit
- 📊 Plotly Dashboard
""")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("🎯 Accuracy", "99.38%")

    with col2:
        st.metric("👨‍🎓 Students", len(df))

    with col3:
        st.metric("📚 Features", "6")

    st.markdown("---")

    st.subheader("✨ Project Features")

    a, b, c = st.columns(3)

    with a:
        st.success("🎯 Student Prediction")

    with b:
        st.info("📊 Interactive Dashboard")

    with c:
        st.warning("🤖 AI Recommendations")

    st.markdown("---")

    st.subheader("📌 How It Works")

    st.write("""
1️⃣ Enter Student Details

2️⃣ Click Predict

3️⃣ AI Analyses Student Performance

4️⃣ Get Instant Result
""")

    st.balloons()
    # ===================================================
# PREDICTION PAGE
# ===================================================

elif page == "🎯 Prediction":

    st.title("🎯 Student Pass / Fail Prediction")

    st.markdown("---")

    left, right = st.columns(2)

    # -----------------------------
    # INPUTS
    # -----------------------------

    with left:

        st.subheader("📚 Academic Details")

        studytime = st.slider(
            "Weekly Study Time",
            1,
            4,
            2,
            help="1:<2 hrs | 2:2-5 hrs | 3:5-10 hrs | 4:>10 hrs"
        )

        failures = st.number_input(
            "Previous Failures",
            min_value=0,
            max_value=5,
            value=0
        )

        absences = st.slider(
            "School Absences",
            0,
            30,
            3
        )

    with right:

        st.subheader("📝 Student Performance")

        famsup = st.selectbox(
            "Family Educational Support",
            ["yes", "no"]
        )

        G1 = st.slider(
            "First Period Grade (G1)",
            0,
            20,
            12
        )

        G2 = st.slider(
            "Second Period Grade (G2)",
            0,
            20,
            13
        )

    st.write("")

    # -----------------------------
    # PREDICT BUTTON
    # -----------------------------

    if st.button("🚀 Predict Student Result", use_container_width=True):

        famsup_encoded = encoder.transform([famsup])[0]

        data = pd.DataFrame(
            [[
                studytime,
                failures,
                absences,
                famsup_encoded,
                G1,
                G2
            ]],
            columns=[
                "studytime",
                "failures",
                "absences",
                "famsup",
                "G1",
                "G2"
            ]
        )

        prediction = model.predict(data)[0]

        probability = model.predict_proba(data)[0]

        confidence = float(max(probability) * 100)

        progress_value = min(max(confidence / 100, 0.0), 1.0)

        st.markdown("---")

        st.subheader("Prediction Result")

        if prediction == 1:

            st.success("🎉 Student is likely to PASS")

            st.progress(progress_value)

            st.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%"
            )

            st.markdown("### ✅ AI Recommendations")

            st.success("""
✔ Continue your current study routine

✔ Maintain regular attendance

✔ Practice previous year question papers

✔ Revise weak subjects weekly

✔ Stay consistent with assignments

✔ Keep improving your academic performance
""")

            st.balloons()

        else:

            st.error("❌ Student is likely to FAIL")

            st.progress(progress_value)

            st.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%"
            )

            st.markdown("### ⚠️ AI Recommendations")

            st.warning("""
✔ Increase your weekly study time

✔ Reduce school absences

✔ Attend remedial classes

✔ Revise difficult topics every day

✔ Seek guidance from teachers

✔ Focus more on weak subjects
""")
            # ===================================================
# DASHBOARD PAGE
# ===================================================

elif page == "📊 Dashboard":

    st.title("📊 Student Performance Dashboard")

    st.markdown("---")

    # -----------------------------
    # Top Statistics
    # -----------------------------

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "👨‍🎓 Total Students",
            len(df)
        )

    with col2:
        st.metric(
            "📚 Average G1",
            round(df["G1"].mean(), 2)
        )

    with col3:
        st.metric(
            "📖 Average G2",
            round(df["G2"].mean(), 2)
        )

    st.markdown("---")

    # -----------------------------
    # Charts
    # -----------------------------

    left, right = st.columns(2)

    with left:

        st.subheader("📈 Grade Distribution")

        fig1 = px.histogram(
            df,
            x="G2",
            nbins=20,
            color_discrete_sequence=["#6C63FF"]
        )

        fig1.update_layout(
            template="plotly_white",
            height=450
        )

        st.plotly_chart(fig1, use_container_width=True)

    with right:

        st.subheader("📚 Study Time vs G2")

        fig2 = px.scatter(
            df,
            x="studytime",
            y="G2",
            color="G2",
            size="absences",
            color_continuous_scale="Viridis"
        )

        fig2.update_layout(
            template="plotly_white",
            height=450
        )

        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("---")

    # -----------------------------
    # Pass vs Fail Pie Chart
    # -----------------------------

    dashboard_df = df.copy()

    dashboard_df["Result"] = dashboard_df["G2"].apply(
        lambda x: "Pass" if x >= 10 else "Fail"
    )

    pie = px.pie(
        dashboard_df,
        names="Result",
        title="🎯 Pass vs Fail Distribution",
        hole=0.45,
        color="Result",
        color_discrete_map={
            "Pass": "#00CC96",
            "Fail": "#EF553B"
        }
    )

    pie.update_layout(height=500)

    st.plotly_chart(
        pie,
        use_container_width=True
    )

    st.markdown("---")

    # -----------------------------
    # Dataset Preview
    # -----------------------------

    st.subheader("📋 Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    st.markdown("---")

    st.success("✅ Dashboard Loaded Successfully")
    # ===================================================
# ABOUT PAGE
# ===================================================

elif page == "ℹ️ About":

    st.title("ℹ️ About This Project")

    st.markdown("---")

    st.header("🎓 AI Student Pass/Fail Prediction System")

    st.write("""
This project uses **Artificial Intelligence** and **Machine Learning**
to predict whether a student is likely to **Pass** or **Fail**
based on academic performance.

The prediction is powered by a trained Machine Learning model
using student performance data.
""")

    st.markdown("---")

    st.subheader("🚀 Technologies Used")

    col1, col2 = st.columns(2)

    with col1:

        st.success("""
✅ Python

✅ Streamlit

✅ Pandas

✅ Plotly
""")

    with col2:

        st.info("""
✅ Machine Learning

✅ Joblib

✅ Scikit-learn

✅ HTML + CSS
""")

    st.markdown("---")

    st.subheader("📚 Dataset Information")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric("👨‍🎓 Total Students", len(df))

    with c2:
        st.metric("📋 Input Features", "6")

    with c3:
        st.metric("🎯 Model Accuracy", "99.38%")

    st.markdown("---")

    st.subheader("📋 Input Features")

    st.write("""
The AI model predicts student performance using:

• Weekly Study Time

• Previous Failures

• School Absences

• Family Educational Support

• First Period Grade (G1)

• Second Period Grade (G2)
""")

    st.markdown("---")

    st.subheader("✨ Project Features")

    st.success("""
✔ AI Student Pass/Fail Prediction

✔ Interactive Dashboard

✔ Performance Analysis

✔ Prediction Confidence Score

✔ AI-Based Recommendations

✔ User-Friendly Interface
""")

    st.markdown("---")

    st.subheader("👩‍💻 Developer")

    st.info("""
**Developed by**

**Sai Harshitha**

Artificial Intelligence & Machine Learning Project

AI Student Pass/Fail Prediction System
""")
    # ===================================================
# FOOTER
# ===================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:gray; padding:15px;">
        <h4>🎓 AI Student Pass/Fail Prediction System</h4>
        <p>Developed by <b>Sai Harshitha</b></p>
        <p>Artificial Intelligence & Machine Learning Project</p>
    </div>
    """,
    unsafe_allow_html=True
)
