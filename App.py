import streamlit as st    #Import Streamlit to create the web application interface.
import pandas as pd       # Import Pandas for data manipulation and creating DataFrames.
import joblib             # Import Joblib to load the saved machine learning model and preprocessing files.

st.title("Ford Car Price Prediction")
model=joblib.load("models/LR_model.pkl")
scaler=joblib.load("models/scaler.pkl")
encoded_columns=joblib.load("models/columns.pkl")

#Q3
st.set_page_config(
    page_title="Ford Car Price Predictor",
    layout="centered"
)

# Q4. Title and Description
st.write("Enter the car details below to predict its selling price.")

#Q5
year=st.number_input(
    "Manufacturing Year",
    min_value=1990,
    max_value=2026,
    value=2020
)
mileage=st.number_input(
    "Mileage",
    min_value=0,
    max_value=300000,
    value=50000
)
tax=st.number_input(
    "Road Tax",
    min_value=0,
    max_value=1000,
    value=150
)
mpg=st.number_input(
    "MPG (Miles Per Gallon)",
    min_value=0.0,
    max_value=200.0,
    value=40.0
)
engine_size=st.number_input(
    "Engine Size",
    min_value=0.5,
    max_value=8.0,
    value=1.5
)

#Q6
transmission=st.selectbox(                 #st.selectbox() is used to create a dropdown menu.
    "Transmission",
    ["Automatic","Manual","Semi-Auto"]
)
fuel_type=st.selectbox(
    "Fuel Type",
    ["Petrol","Diesel","Hybrid","Electric"]
)
car_model=st.text_input(
    "Enter Car Model Name"
)

#Q7
#Q7. (Text Input and Predict Button)
model_name = st.text_input(
    "Model","Focus"
)

#Q8
# Create Predict Button
predict=st.button("Predict Price")
if predict:
    input_data=pd.DataFrame({
        "year":[year],
        "mileage":[mileage],
        "tax":[tax],
        "mpg":[mpg],
        "engineSize":[engine_size],
        "transmission":[transmission],
        "fuelType":[fuel_type],
        "model":[car_model]
    })
    st.write("Input Data:")
    st.dataframe(input_data)
    # One-Hot Encoding
    input_encoded=pd.get_dummies(input_data)
    # Align columns with training columns
    input_encoded=input_encoded.reindex(
        columns=encoded_columns,
        fill_value=0
    )
    st.write("Encoded Data:")
    st.dataframe(input_encoded)


