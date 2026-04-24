import streamlit as st
import pandas as pd
import joblib

# 1. Page Styling
st.set_page_config(page_title="AI-Bridge Healthy Status Predictor", layout="centered")

st.title("Admission Chance Predictor")
st.write("Enter the details to predict Admission.")

try:
    # 2. Load the trained model Glucose','Bloodpressure','BMI
    model = joblib.load('Students_Details.pkl')

    # 3. Create a Layout with Columns for User Input
    col1, col2, col3 = st.columns(3)

    with col1:
       gre = st.number_input("Enter the GRE Score", min_value=290.0, max_value=340.0, value=290.0)

    with col2:
        ur = st.number_input("Enter the University Rating", min_value=1.0, max_value=5.0, value=1.0)

    with col3:
        gpa = st.number_input("Enter the GPA", min_value=2.0, max_value=4.0, value=2.0)

    # 4. Create a 'Predict' button
    if st.button("Admission Chance Prediction"):
        # Create a DataFrame from the dynamic user input
        user_input = pd.DataFrame([{
            'GRE Score': gre,
            'University Rating': ur,
            'GPA': gpa
        }])

        # Get prediction
        prediction = model.predict(user_input)

        # 5. Display Result in a nice box
        st.divider()
        st.subheader("Results")
        st.metric(label="Estimate Chance of Admission", value=f"{prediction[0]:.2f}")

        # Show how the input compares
        st.bar_chart(user_input.T)

except Exception as e:
    st.error(f"Model Error: {e}")
