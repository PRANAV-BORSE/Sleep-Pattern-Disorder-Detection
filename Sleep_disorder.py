#venv\Scripts\activate
#streamlit run Sleep_disorder.py
import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load dataset
file_path = r"C:\Users\prana\PycharmProjects\oop\Modified_Sleep_Dataset (3).xlsx"
df = pd.read_excel(file_path)

# Drop unnecessary column
if 'Person ID' in df.columns:
    df.drop(columns=['Person ID'], inplace=True)

# *Drop rows where 'Sleep Disorder' is NaN (Target variable must be complete)*
df = df.dropna(subset=['Sleep Disorder'])

# Define categorical and numerical columns
categorical_cols = ['Gender', 'Occupation', 'BMI Category', 'Activity Level', 'Stress Level', 'Sleep Satisfaction']
numerical_cols = ['Age', 'Sleep Duration', 'Systolic BP', 'Diastolic BP', 'Heart Rate', 'Daily Steps']

# *Fill missing values*
df[categorical_cols] = df[categorical_cols].fillna(df[categorical_cols].mode().iloc[0])
df[numerical_cols] = df[numerical_cols].fillna(df[numerical_cols].median())

# *One-Hot Encode categorical features*
encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
encoded_data = encoder.fit_transform(df[categorical_cols])

# Convert encoded data to DataFrame and reset index
encoded_df = pd.DataFrame(encoded_data, columns=encoder.get_feature_names_out(categorical_cols), index=df.index)

# Merge numerical and encoded categorical data
df_final = pd.concat([df[numerical_cols], encoded_df, df['Sleep Disorder']], axis=1)

# *Ensure no NaN values remain*
df_final = df_final.dropna()

# *Define features and target*
X = df_final.drop(columns=['Sleep Disorder'])
y = df_final['Sleep Disorder']

# *Split dataset*
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# *Scale numerical features*
scaler = StandardScaler()
X_train[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
X_test[numerical_cols] = scaler.transform(X_test[numerical_cols])

# *Train Random Forest model*
clf = RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_split=5, random_state=42)
clf.fit(X_train, y_train)

# *Evaluate accuracy*
accuracy = accuracy_score(y_test, clf.predict(X_test))
st.write(f"### Model Accuracy: {accuracy:.2f}")

# *Streamlit App*
st.title("Sleep Disorder Detection")

# *Data Visualization*
st.subheader("Data Visualization")
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
sns.countplot(x='Sleep Disorder', data=df, ax=ax[0], palette='Blues')
ax[0].set_title("Distribution of Sleep Disorders")
ax[0].tick_params(axis='x', rotation=90)
avg_sleep_duration = df.groupby('Sleep Disorder')['Sleep Duration'].mean().reset_index()
sns.lineplot(x='Sleep Disorder', y='Sleep Duration', data=avg_sleep_duration, marker='o', color='coral', ax=ax[1])
ax[1].set_title("Average Sleep Duration Across Disorders")
ax[1].tick_params(axis='x', rotation=90)
st.pyplot(fig)

# *User Input for Prediction*
gender = st.selectbox("Gender", df['Gender'].unique())
age = st.slider("Age", int(df['Age'].min()), int(df['Age'].max()))
occupation = st.selectbox("Occupation", df['Occupation'].unique())
sleep_duration = st.number_input("Sleep Duration (hours)", min_value=0.0, max_value=12.0, step=0.1)
quality_of_sleep = st.selectbox("Quality of Sleep", df['Sleep Satisfaction'].unique())
activity_level = st.selectbox("Activity Level", df['Activity Level'].unique())
stress_level = st.selectbox("Stress Level", df['Stress Level'].unique())
bmi_category = st.selectbox("BMI Category", df['BMI Category'].unique())
heart_rate = st.number_input("Heart Rate", min_value=40, max_value=150, step=1)
systolic_bp = st.number_input("Systolic BP", min_value=80, max_value=200, step=1)
diastolic_bp = st.number_input("Diastolic BP", min_value=50, max_value=150, step=1)
daily_steps = st.number_input("Daily Steps", min_value=1000, max_value=20000, step=500)

# *Predict Button*
if st.button("Detect Sleep Disorder"):
    # Create a DataFrame for numerical inputs
    input_data = pd.DataFrame([[age, sleep_duration, systolic_bp, diastolic_bp, heart_rate, daily_steps]],
                              columns=numerical_cols)

    # *Encode categorical inputs*
    input_cat = pd.DataFrame(
        encoder.transform([[gender, occupation, bmi_category, activity_level, stress_level, quality_of_sleep]]),
        columns=encoder.get_feature_names_out(categorical_cols))

    # *Ensure no NaN in the user input*
    input_final = pd.concat([input_data, input_cat], axis=1).fillna(0)

    # Scale numerical input
    input_final[numerical_cols] = scaler.transform(input_final[numerical_cols])

    # *Make Prediction*
    prediction = clf.predict(input_final)[0]
    st.write(f"### Detected Sleep Disorder: {prediction}")

    # Combined Precautions
    combined_precautions = {
        "Insomnia": "Avoid caffeine, follow a sleep schedule, and maintain low stress.",
        "Sleep Apnea": "Maintain a healthy weight, use CPAP if prescribed, and avoid alcohol.",
        "Hypersomnia": "Stay active, avoid alcohol, and get enough light exposure.",
        "Restless Leg Syndrome": "Exercise regularly, avoid caffeine, and ensure good sleep habits.",
        "Narcolepsy": "Take short naps, avoid alcohol, and maintain a sleep schedule.",
        "Parasomnia": "Ensure a safe sleep environment, follow a routine, and manage stress.",
        "Circadian Rhythm Disorder": "Keep a consistent sleep-wake cycle and get morning sunlight.",
        "Bruxism": "Practice stress management techniques and maintain good sleep hygiene.",
        "Sleep Paralysis": "Reduce stress, maintain a consistent sleep schedule, and avoid sleeping on your back."
    }

    # Precautions by Occupation
    occupation_precautions = {
        "Athlete": "Prioritize recovery sleep and avoid overtraining before bedtime.",
        "Artist": "Maintain a regular sleep schedule and manage stress creatively.",
        "Doctor": "Ensure sufficient rest between shifts and limit caffeine before sleep.",
        "Nurse": "Adopt consistent sleep routines and avoid shift work sleep deprivation.",
        "Engineer": "Reduce screen exposure before bed and manage stress levels.",
        "Salesperson": "Stay hydrated and establish a bedtime routine.",
        "Office Worker": "Take regular breaks from screens and practice mindfulness.",
        "Student": "Maintain a regular sleep schedule and avoid last-minute cramming at night."
    }
    if prediction in combined_precautions:
        st.write(f"### General Precaution for {prediction}:")
        st.write(combined_precautions[prediction])

    if occupation in occupation_precautions:
        st.write(f"### Precaution for {occupation}:")
        st.write(occupation_precautions[occupation])
