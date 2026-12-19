import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# =========================================================
# PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="Student Dropout Prediction | Jaya Jaya Institut",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"

# =========================================================
# MODEL ARTIFACTS
# =========================================================
@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_DIR / "model_rf.pkl")
    scaler = joblib.load(MODEL_DIR / "scaler.pkl")
    label_encoder = joblib.load(MODEL_DIR / "label_encoder.pkl")
    return model, scaler, label_encoder

try:
    model, scaler, label_encoder = load_artifacts()
except Exception as e:
    st.error(
        "Model belum berhasil dimuat. Pastikan file berikut tersedia di folder model: "
        "model_rf.pkl, scaler.pkl, dan label_encoder.pkl."
    )
    st.exception(e)
    st.stop()

# =========================================================
# FEATURES
# Urutan dan nama fitur harus sama dengan proses training.
# =========================================================
FEATURES = [
    "Marital_status",
    "Application_mode",
    "Application_order",
    "Course",
    "Daytime_evening_attendance",
    "Previous_qualification",
    "Previous_qualification_grade",
    "Nacionality",
    "Mothers_qualification",
    "Fathers_qualification",
    "Mothers_occupation",
    "Fathers_occupation",
    "Admission_grade",
    "Displaced",
    "Educational_special_needs",
    "Debtor",
    "Tuition_fees_up_to_date",
    "Gender",
    "Scholarship_holder",
    "Age_at_enrollment",
    "International",
    "Curricular_units_1st_sem_credited",
    "Curricular_units_1st_sem_enrolled",
    "Curricular_units_1st_sem_evaluations",
    "Curricular_units_1st_sem_approved",
    "Curricular_units_1st_sem_grade",
    "Curricular_units_1st_sem_without_evaluations",
    "Curricular_units_2nd_sem_credited",
    "Curricular_units_2nd_sem_enrolled",
    "Curricular_units_2nd_sem_evaluations",
    "Curricular_units_2nd_sem_approved",
    "Curricular_units_2nd_sem_grade",
    "Curricular_units_2nd_sem_without_evaluations",
    "Unemployment_rate",
    "Inflation_rate",
    "GDP"
]

# =========================================================
# CATEGORY LABELS
# Keep actual dataset codes as values. Labels are user-facing.
# Confirm/extend mappings using the dataset's official data
# dictionary before using this app operationally.
# =========================================================
MARITAL_STATUS = {
    1: "1 - Single",
    2: "2 - Married",
    3: "3 - Widower",
    4: "4 - Divorced",
    5: "5 - Facto Union",
    6: "6 - Legally Separated"
}

APPLICATION_MODE_OPTIONS = {
    1: "1 - 1st phase - general contingent",
    2: "2 - Ordinance No. 612/93",
    5: "5 - 1st phase - special contingent (Azores Island)",
    7: "7 - Holders of other higher courses",
    10: "10 - Ordinance No. 854-B/99",
    15: "15 - International student (bachelor)",
    16: "16 - 1st phase - special contingent (Madeira Island)",
    17: "17 - 2nd phase - general contingent",
    18: "18 - 3rd phase - general contingent",
    26: "26 - Ordinance No. 533-A/99, item b2 (Different Plan)",
    27: "27 - Ordinance No. 533-A/99, item b3 (Other Institution)",
    39: "39 - Over 23 years old",
    42: "42 - Transfer",
    43: "43 - Change of course",
    44: "44 - Technological specialization diploma holders",
    51: "51 - Change of institution/course",
    53: "53 - Short cycle diploma holders",
    57: "57 - Change of institution/course (International)"
}

COURSE_OPTIONS = {
    33: "33 - Biofuel Production Technologies",
    171: "171 - Animation and Multimedia Design",
    8014: "8014 - Social Service (evening attendance)",
    9003: "9003 - Agronomy",
    9070: "9070 - Communication Design",
    9085: "9085 - Veterinary Nursing",
    9119: "9119 - Informatics Engineering",
    9130: "9130 - Equinculture",
    9147: "9147 - Management",
    9238: "9238 - Social Service",
    9254: "9254 - Tourism",
    9500: "9500 - Nursing",
    9556: "9556 - Oral Hygiene",
    9670: "9670 - Advertising and Marketing Management",
    9773: "9773 - Journalism and Communication",
    9853: "9853 - Basic Education",
    9991: "9991 - Management (evening attendance)"
}

PREVIOUS_QUALIFICATION_OPTIONS = {
    1: "1 - Secondary education",
    2: "2 - Higher education - bachelor's degree",
    3: "3 - Higher education - degree",
    4: "4 - Higher education - master's",
    5: "5 - Higher education - doctorate",
    6: "6 - Frequency of higher education",
    9: "9 - 12th year of schooling - not completed",
    10: "10 - 11th year of schooling - not completed",
    12: "12 - Other - 11th year of schooling",
    14: "14 - 10th year of schooling",
    15: "15 - 10th year of schooling - not completed",
    19: "19 - Basic education 3rd cycle (9th/10th/11th year) or equivalent",
    38: "38 - Basic education 2nd cycle (6th/7th/8th year) or equivalent",
    39: "39 - Technological specialization course",
    40: "40 - Higher education - degree (1st cycle)",
    42: "42 - Professional higher technical course",
    43: "43 - Higher education - master (2nd cycle)"
}

NATIONALITY_OPTIONS = {
    1: "1 - Portuguese",
    2: "2 - German",
    6: "6 - Spanish",
    11: "11 - Italian",
    13: "13 - Dutch",
    14: "14 - English",
    17: "17 - Lithuanian",
    21: "21 - Angolan",
    22: "22 - Cape Verdean",
    24: "24 - Guinean",
    25: "25 - Mozambican",
    26: "26 - Santomean",
    32: "32 - Turkish",
    41: "41 - Brazilian",
    62: "62 - Romanian",
    100: "100 - Moldova (Republic of)",
    101: "101 - Mexican",
    103: "103 - Ukrainian",
    105: "105 - Russian",
    108: "108 - Cuban",
    109: "109 - Colombian"
}

APPLICATION_ORDER_OPTIONS = {
    code: f"{code} - {('First choice' if code == 0 else 'Last choice' if code == 9 else f'Preference order {code}')}"
    for code in range(10)
}

# Full parent education-level mappings from the UCI dataset documentation.
MOTHER_QUALIFICATION_OPTIONS = {
    1: "1 - Secondary Education - 12th Year of Schooling or Equivalent",
    2: "2 - Higher Education - Bachelor's Degree",
    3: "3 - Higher Education - Degree",
    4: "4 - Higher Education - Master's",
    5: "5 - Higher Education - Doctorate",
    6: "6 - Frequency of Higher Education",
    9: "9 - 12th Year of Schooling - Not Completed",
    10: "10 - 11th Year of Schooling - Not Completed",
    11: "11 - 7th Year (Old System)",
    12: "12 - Other - 11th Year of Schooling",
    14: "14 - 10th Year of Schooling",
    18: "18 - General Commerce Course",
    19: "19 - Basic Education 3rd Cycle (9th/10th/11th Year) or Equivalent",
    22: "22 - Technical-Professional Course",
    26: "26 - 7th Year of Schooling",
    27: "27 - 2nd Cycle of General High School Course",
    29: "29 - 9th Year of Schooling - Not Completed",
    30: "30 - 8th Year of Schooling",
    34: "34 - Unknown",
    35: "35 - Cannot Read or Write",
    36: "36 - Can Read, but Has Not Completed 4th Year",
    37: "37 - Basic Education 1st Cycle (4th/5th Year) or Equivalent",
    38: "38 - Basic Education 2nd Cycle (6th/7th/8th Year) or Equivalent",
    39: "39 - Technological Specialization Course",
    40: "40 - Higher Education Degree (1st Cycle)",
    41: "41 - Specialized Higher Studies Course",
    42: "42 - Professional Higher Technical Course",
    43: "43 - Higher Education Master's (2nd Cycle)",
    44: "44 - Higher Education Doctorate (3rd Cycle)"
}

FATHER_QUALIFICATION_OPTIONS = {
    1: "1 - Secondary Education - 12th Year of Schooling or Equivalent",
    2: "2 - Higher Education - Bachelor's Degree",
    3: "3 - Higher Education - Degree",
    4: "4 - Higher Education - Master's",
    5: "5 - Higher Education - Doctorate",
    6: "6 - Frequency of Higher Education",
    9: "9 - 12th Year of Schooling - Not Completed",
    10: "10 - 11th Year of Schooling - Not Completed",
    11: "11 - 7th Year (Old System)",
    12: "12 - Other - 11th Year of Schooling",
    13: "13 - 2nd Year Complementary High School Course",
    14: "14 - 10th Year of Schooling",
    18: "18 - General Commerce Course",
    19: "19 - Basic Education 3rd Cycle (9th/10th/11th Year) or Equivalent",
    20: "20 - Complementary High School Course",
    22: "22 - Technical-Professional Course",
    25: "25 - Complementary High School Course - Not Completed",
    26: "26 - 7th Year of Schooling",
    27: "27 - 2nd Cycle of General High School Course",
    29: "29 - 9th Year of Schooling - Not Completed",
    30: "30 - 8th Year of Schooling",
    31: "31 - General Course of Administration and Commerce",
    33: "33 - Supplementary Accounting and Administration",
    34: "34 - Unknown",
    35: "35 - Cannot Read or Write",
    36: "36 - Can Read, but Has Not Completed 4th Year",
    37: "37 - Basic Education 1st Cycle (4th/5th Year) or Equivalent",
    38: "38 - Basic Education 2nd Cycle (6th/7th/8th Year) or Equivalent",
    39: "39 - Technological Specialization Course",
    40: "40 - Higher Education Degree (1st Cycle)",
    41: "41 - Specialized Higher Studies Course",
    42: "42 - Professional Higher Technical Course",
    43: "43 - Higher Education Master's (2nd Cycle)",
    44: "44 - Higher Education Doctorate (3rd Cycle)"
}

COMMON_OCCUPATIONS = {
    0: "0 - Student",
    1: "1 - Legislators, Executive Bodies, Directors and Managers",
    2: "2 - Intellectual and Scientific Professionals",
    3: "3 - Intermediate-Level Technicians and Professionals",
    4: "4 - Administrative Staff",
    5: "5 - Personal Services, Security, Sales and Related Workers",
    6: "6 - Skilled Agriculture, Fisheries and Forestry Workers",
    7: "7 - Industry, Construction and Craft Workers",
    8: "8 - Machine Operators and Assembly Workers",
    9: "9 - Unskilled Workers",
    10: "10 - Armed Forces Professions",
    90: "90 - Other Situation",
    99: "99 - Not Specified / Blank Category",
    122: "122 - Health Professionals",
    123: "123 - Teachers",
    125: "125 - Information and Communication Technology Specialists",
    131: "131 - Science and Engineering Technicians",
    132: "132 - Health Associate Professionals",
    134: "134 - Legal, Social, Sports and Cultural Associate Professionals",
    141: "141 - Office Workers, Secretaries and Data Processing Operators",
    143: "143 - Accounting, Statistics, Finance and Registry Operators",
    144: "144 - Other Administrative Support Staff",
    151: "151 - Personal Service Workers",
    152: "152 - Salespersons",
    153: "153 - Personal Care Workers",
    171: "171 - Skilled Construction Workers (Except Electricians)",
    173: "173 - Printing, Precision Instrument, Jewellery and Craft Workers",
    175: "175 - Food Processing, Woodworking, Clothing and Other Craft Workers",
    191: "191 - Cleaning Workers",
    192: "192 - Unskilled Agriculture, Animal, Fisheries and Forestry Workers",
    193: "193 - Unskilled Extractive, Construction, Manufacturing and Transport Workers",
    194: "194 - Meal Preparation Assistants"
}
MOTHER_OCCUPATION_OPTIONS = COMMON_OCCUPATIONS
FATHER_OCCUPATION_OPTIONS = {
    **COMMON_OCCUPATIONS,
    101: "101 - Armed Forces Officers",
    102: "102 - Armed Forces Sergeants",
    103: "103 - Other Armed Forces Personnel",
    112: "112 - Directors of Administrative and Commercial Services",
    114: "114 - Directors of Hotel, Catering, Trade and Other Services",
    121: "121 - Physical Science, Mathematics, Engineering and Related Professionals",
    124: "124 - Finance, Accounting, Administration and Public/Commercial Relations Professionals",
    135: "135 - Information and Communication Technology Technicians",
    154: "154 - Protection and Security Services Personnel",
    161: "161 - Market-Oriented Skilled Farmers and Animal Producers",
    163: "163 - Subsistence Farmers, Livestock Keepers, Fishers, Hunters and Gatherers",
    172: "172 - Metallurgy, Metalworking and Related Skilled Workers",
    174: "174 - Electricity and Electronics Skilled Workers",
    181: "181 - Fixed Plant and Machine Operators",
    182: "182 - Assembly Workers",
    183: "183 - Vehicle Drivers and Mobile Equipment Operators",
    195: "195 - Street Vendors (Except Food) and Street Service Providers"
}

# Binary code labels from the dataset README.
YES_NO_OPTIONS = {0: "No", 1: "Yes"}
GENDER_OPTIONS = {0: "Female", 1: "Male"}
ATTENDANCE_OPTIONS = {0: "Evening", 1: "Daytime"}

# =========================================================
# HELPER FUNCTIONS
# =========================================================
def predict_dataframe(data):
    """Predict status and class probabilities for a dataframe."""
    missing = [column for column in FEATURES if column not in data.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))

    X = data[FEATURES].copy()

    # Convert model features to numeric; reject nonnumeric values.
    for column in FEATURES:
        X[column] = pd.to_numeric(X[column], errors="coerce")

    if X.isnull().any().any():
        bad_columns = X.columns[X.isnull().any()].tolist()
        raise ValueError(
            "Some required feature values are missing or non-numeric: "
            + ", ".join(bad_columns)
        )

    X_scaled = scaler.transform(X)
    predictions = model.predict(X_scaled)
    probabilities = model.predict_proba(X_scaled)
    labels = label_encoder.inverse_transform(predictions)

    result = data.copy()
    result["Predicted_Status"] = labels

    for index, class_name in enumerate(label_encoder.classes_):
        result[f"Probability_{class_name}_Percent"] = (
            probabilities[:, index] * 100
        ).round(2)

    result["Highest_Probability_Percent"] = (
        probabilities.max(axis=1) * 100
    ).round(2)

    return result, probabilities


def show_probability_chart(probability_row, class_names):
    probability_df = pd.DataFrame({
        "Status": class_names,
        "Probability": probability_row
    }).set_index("Status")
    st.bar_chart(probability_df)


def display_status_result(status, probabilities, class_names):
    st.subheader("Prediction Result")

    if status == "Dropout":
        st.error("⚠️ Predicted Status: Dropout")
        st.write(
            "The model identifies this student as potentially at risk "
            "of leaving the institution. Consider reviewing academic, "
            "financial, and student-support needs."
        )
    elif status == "Enrolled":
        st.warning("📘 Predicted Status: Enrolled")
        st.write(
            "The model predicts that the student may remain enrolled. "
            "Academic progress should continue to be monitored."
        )
    else:
        st.success("🎓 Predicted Status: Graduate")
        st.write(
            "The model predicts that the student may successfully "
            "complete the study program."
        )

    st.markdown("### Class Probabilities")
    probability_df = pd.DataFrame({
        "Status": class_names,
        "Probability (%)": (probabilities * 100).round(2)
    }).sort_values("Probability (%)", ascending=False)

    for _, row in probability_df.iterrows():
        st.write(f"**{row['Status']} — {row['Probability (%)']:.1f}%**")
        st.progress(float(row["Probability (%)"]) / 100)


# =========================================================
# SIDEBAR / NAVIGATION
# =========================================================
with st.sidebar:
    st.title("🎓 Jaya Jaya Institut")
    st.caption("Student Success & Retention System")
    page = st.radio(
        "Navigation",
        ["Single Prediction", "Batch Prediction", "About"],
        label_visibility="collapsed"
    )
    st.divider()
    st.caption(
        "Machine learning predictions are decision-support estimates, "
        "not definitive judgments about a student's future."
    )

# =========================================================
# HEADER
# =========================================================
st.title("🎓 Student Dropout Prediction")
st.markdown(
    "Identify potential student outcomes using demographic, financial, "
    "and academic information."
)
st.markdown("---")

# =========================================================
# SINGLE PREDICTION
# =========================================================
if page == "Single Prediction":
    st.subheader("Student Information")
    st.info(
        "Complete the sections below. Category inputs show readable labels "
        "where mappings are available; the model receives the original "
        "numeric dataset codes."
    )

    with st.form("single_prediction_form"):
        tab1, tab2, tab3, tab4 = st.tabs([
            "👤 Demographic",
            "💰 Financial",
            "📚 Enrollment",
            "📊 Semester Performance"
        ])

        with tab1:
            st.markdown("#### Demographic Information")
            col1, col2 = st.columns(2)

            with col1:
                marital_status = st.selectbox(
                    "Marital Status",
                    options=list(MARITAL_STATUS.keys()),
                    format_func=lambda x: MARITAL_STATUS[x]
                )
                gender = st.selectbox(
                    "Gender",
                    options=list(GENDER_OPTIONS.keys()),
                    format_func=lambda x: GENDER_OPTIONS[x]
                )
                age_at_enrollment = st.number_input(
                    "Age at Enrollment",
                    min_value=17, max_value=70, value=20
                )
                nationality = st.selectbox(
                    "Nationality",
                    options=list(NATIONALITY_OPTIONS.keys()),
                    format_func=lambda x: NATIONALITY_OPTIONS[x]
                )
                international = st.selectbox(
                    "International Student",
                    options=list(YES_NO_OPTIONS.keys()),
                    format_func=lambda x: YES_NO_OPTIONS[x]
                )

            with col2:
                displaced = st.selectbox(
                    "Displaced Student",
                    options=list(YES_NO_OPTIONS.keys()),
                    format_func=lambda x: YES_NO_OPTIONS[x]
                )
                educational_special_needs = st.selectbox(
                    "Educational Special Needs",
                    options=list(YES_NO_OPTIONS.keys()),
                    format_func=lambda x: YES_NO_OPTIONS[x]
                )
                mothers_occupation = st.selectbox(
                    "Mother's Occupation",
                    options=list(MOTHER_OCCUPATION_OPTIONS.keys()),
                    format_func=lambda x: MOTHER_OCCUPATION_OPTIONS[x]
                )
                fathers_occupation = st.selectbox(
                    "Father's Occupation",
                    options=list(FATHER_OCCUPATION_OPTIONS.keys()),
                    format_func=lambda x: FATHER_OCCUPATION_OPTIONS[x]
                )
                mothers_qualification = st.selectbox(
                    "Mother's Education",
                    options=list(MOTHER_QUALIFICATION_OPTIONS.keys()),
                    format_func=lambda x: MOTHER_QUALIFICATION_OPTIONS[x]
                )
                fathers_qualification = st.selectbox(
                    "Father's Education",
                    options=list(FATHER_QUALIFICATION_OPTIONS.keys()),
                    format_func=lambda x: FATHER_QUALIFICATION_OPTIONS[x]
                )

        with tab2:
            st.markdown("#### Financial Information")
            col1, col2 = st.columns(2)

            with col1:
                debtor = st.selectbox(
                    "Has Outstanding Debt?",
                    options=list(YES_NO_OPTIONS.keys()),
                    format_func=lambda x: YES_NO_OPTIONS[x]
                )
                tuition_fees_up_to_date = st.selectbox(
                    "Tuition Fees Up to Date?",
                    options=list(YES_NO_OPTIONS.keys()),
                    format_func=lambda x: YES_NO_OPTIONS[x]
                )

            with col2:
                scholarship_holder = st.selectbox(
                    "Scholarship Holder",
                    options=list(YES_NO_OPTIONS.keys()),
                    format_func=lambda x: YES_NO_OPTIONS[x]
                )

            st.markdown("#### Economic Indicators at Enrollment")
            col3, col4, col5 = st.columns(3)

            with col3:
                unemployment_rate = st.number_input(
                    "Unemployment Rate (%)",
                    value=11.1,
                    step=0.1,
                    format="%.1f",
                    help="Gunakan tombol + atau - untuk mengubah nilai sebesar 0.1%."
                )
            with col4:
                inflation_rate = st.number_input(
                    "Inflation Rate (%)",
                    value=1.4,
                    step=0.1,
                    format="%.1f",
                    help="Gunakan tombol + atau - untuk mengubah nilai sebesar 0.1%."
                )
            with col5:
                gdp = st.number_input(
                    "GDP",
                    value=0.32,
                    step=0.01,
                    format="%.2f"
                )

        with tab3:
            st.markdown("#### Enrollment and Previous Education")
            col1, col2 = st.columns(2)

            with col1:
                application_mode = st.selectbox(
                    "Application Method",
                    options=list(APPLICATION_MODE_OPTIONS.keys()),
                    format_func=lambda x: APPLICATION_MODE_OPTIONS[x]
                )
                application_order = st.selectbox(
                    "Application Preference Order",
                    options=list(APPLICATION_ORDER_OPTIONS.keys()),
                    format_func=lambda x: APPLICATION_ORDER_OPTIONS[x],
                    help="Dataset codes range from 0 (first choice) to 9 (last choice)."
                )
                course = st.selectbox(
                    "Study Program",
                    options=list(COURSE_OPTIONS.keys()),
                    format_func=lambda x: COURSE_OPTIONS[x]
                )
                daytime_evening_attendance = st.selectbox(
                    "Class Schedule",
                    options=list(ATTENDANCE_OPTIONS.keys()),
                    format_func=lambda x: ATTENDANCE_OPTIONS[x]
                )

            with col2:
                previous_qualification = st.selectbox(
                    "Previous Qualification",
                    options=list(PREVIOUS_QUALIFICATION_OPTIONS.keys()),
                    format_func=lambda x: PREVIOUS_QUALIFICATION_OPTIONS[x]
                )
                previous_qualification_grade = st.number_input(
                    "Previous Qualification Grade",
                    min_value=0.0, max_value=200.0, value=130.0
                )
                admission_grade = st.number_input(
                    "Admission Grade",
                    min_value=0.0, max_value=200.0, value=127.0
                )

        with tab4:
            st.markdown("#### Semester 1")
            col1, col2, col3 = st.columns(3)

            with col1:
                cu_1st_credited = st.number_input(
                    "Credited Units (Sem 1)", min_value=0, value=0
                )
                cu_1st_enrolled = st.number_input(
                    "Enrolled Units (Sem 1)", min_value=0, value=6
                )
            with col2:
                cu_1st_evaluations = st.number_input(
                    "Evaluated Units (Sem 1)", min_value=0, value=8
                )
                cu_1st_approved = st.number_input(
                    "Approved Units (Sem 1)", min_value=0, value=5
                )
            with col3:
                cu_1st_grade = st.number_input(
                    "Average Grade (Sem 1)",
                    min_value=0.0, max_value=20.0, value=12.0
                )
                cu_1st_without_eval = st.number_input(
                    "Units Without Evaluation (Sem 1)",
                    min_value=0, value=0
                )

            st.markdown("#### Semester 2")
            col4, col5, col6 = st.columns(3)

            with col4:
                cu_2nd_credited = st.number_input(
                    "Credited Units (Sem 2)", min_value=0, value=0
                )
                cu_2nd_enrolled = st.number_input(
                    "Enrolled Units (Sem 2)", min_value=0, value=6
                )
            with col5:
                cu_2nd_evaluations = st.number_input(
                    "Evaluated Units (Sem 2)", min_value=0, value=8
                )
                cu_2nd_approved = st.number_input(
                    "Approved Units (Sem 2)", min_value=0, value=5
                )
            with col6:
                cu_2nd_grade = st.number_input(
                    "Average Grade (Sem 2)",
                    min_value=0.0, max_value=20.0, value=12.0
                )
                cu_2nd_without_eval = st.number_input(
                    "Units Without Evaluation (Sem 2)",
                    min_value=0, value=0
                )

        submitted = st.form_submit_button(
            "🔍 Predict Student Status",
            use_container_width=True,
            type="primary"
        )

    if submitted:
        input_data = pd.DataFrame([{
            "Marital_status": marital_status,
            "Application_mode": application_mode,
            "Application_order": application_order,
            "Course": course,
            "Daytime_evening_attendance": daytime_evening_attendance,
            "Previous_qualification": previous_qualification,
            "Previous_qualification_grade": previous_qualification_grade,
            "Nacionality": nationality,
            "Mothers_qualification": mothers_qualification,
            "Fathers_qualification": fathers_qualification,
            "Mothers_occupation": mothers_occupation,
            "Fathers_occupation": fathers_occupation,
            "Admission_grade": admission_grade,
            "Displaced": displaced,
            "Educational_special_needs": educational_special_needs,
            "Debtor": debtor,
            "Tuition_fees_up_to_date": tuition_fees_up_to_date,
            "Gender": gender,
            "Scholarship_holder": scholarship_holder,
            "Age_at_enrollment": age_at_enrollment,
            "International": international,
            "Curricular_units_1st_sem_credited": cu_1st_credited,
            "Curricular_units_1st_sem_enrolled": cu_1st_enrolled,
            "Curricular_units_1st_sem_evaluations": cu_1st_evaluations,
            "Curricular_units_1st_sem_approved": cu_1st_approved,
            "Curricular_units_1st_sem_grade": cu_1st_grade,
            "Curricular_units_1st_sem_without_evaluations": cu_1st_without_eval,
            "Curricular_units_2nd_sem_credited": cu_2nd_credited,
            "Curricular_units_2nd_sem_enrolled": cu_2nd_enrolled,
            "Curricular_units_2nd_sem_evaluations": cu_2nd_evaluations,
            "Curricular_units_2nd_sem_approved": cu_2nd_approved,
            "Curricular_units_2nd_sem_grade": cu_2nd_grade,
            "Curricular_units_2nd_sem_without_evaluations": cu_2nd_without_eval,
            "Unemployment_rate": unemployment_rate,
            "Inflation_rate": inflation_rate,
            "GDP": gdp
        }])

        try:
            X_scaled = scaler.transform(input_data[FEATURES])
            prediction = model.predict(X_scaled)[0]
            probabilities = model.predict_proba(X_scaled)[0]
            predicted_label = label_encoder.inverse_transform([prediction])[0]

            st.markdown("---")
            display_status_result(
                predicted_label,
                probabilities,
                label_encoder.classes_
            )

        except Exception as e:
            st.error("Prediction failed. Please check the model and input format.")
            st.exception(e)

# =========================================================
# BATCH PREDICTION
# =========================================================
elif page == "Batch Prediction":
    st.subheader("Batch Student Prediction")
    st.write(
        "Upload a CSV file containing multiple student records. "
        "The file must include all 36 model features with the same "
        "column names and numeric encoding used during training."
    )

    with st.expander("Required CSV columns"):
        st.code(", ".join(FEATURES), language="text")

    uploaded_file = st.file_uploader(
        "Upload Student Dataset (CSV)",
        type=["csv"],
        help="Upload a CSV with the model's required feature columns."
    )

    if uploaded_file is not None:
        try:
            batch_data = pd.read_csv(uploaded_file)

            st.markdown("### Dataset Preview")
            st.dataframe(
                batch_data.head(10),
                use_container_width=True
            )
            st.caption(f"Rows: {len(batch_data):,} | Columns: {len(batch_data.columns)}")

            missing_columns = [
                column for column in FEATURES
                if column not in batch_data.columns
            ]

            if missing_columns:
                st.error("The uploaded file is missing required model features.")
                st.write(missing_columns)
            elif batch_data.empty:
                st.warning("The uploaded CSV contains no student records.")
            else:
                if st.button(
                    "🔍 Predict All Students",
                    type="primary",
                    use_container_width=True
                ):
                    with st.spinner("Running predictions for uploaded students..."):
                        try:
                            result, probabilities = predict_dataframe(batch_data)
                            st.session_state["batch_result"] = result
                            st.session_state["batch_probabilities"] = probabilities
                        except Exception as e:
                            st.error(f"Batch prediction failed: {e}")

            if "batch_result" in st.session_state:
                result = st.session_state["batch_result"]

                st.markdown("---")
                st.markdown("## 📊 Batch Prediction Results")

                total_students = len(result)
                dropout_count = (result["Predicted_Status"] == "Dropout").sum()
                enrolled_count = (result["Predicted_Status"] == "Enrolled").sum()
                graduate_count = (result["Predicted_Status"] == "Graduate").sum()

                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Total Students", f"{total_students:,}")
                col2.metric("Dropout", f"{dropout_count:,}")
                col3.metric("Enrolled", f"{enrolled_count:,}")
                col4.metric("Graduate", f"{graduate_count:,}")

                st.markdown("### Status Distribution")
                status_counts = result["Predicted_Status"].value_counts()
                st.bar_chart(status_counts)

                st.markdown("### Detailed Predictions")
                st.dataframe(result, use_container_width=True)

                csv_result = result.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "📥 Download Prediction Results (CSV)",
                    data=csv_result,
                    file_name="student_prediction_results.csv",
                    mime="text/csv",
                    use_container_width=True
                )

        except Exception as e:
            st.error(f"Unable to read the uploaded file: {e}")

# =========================================================
# ABOUT
# =========================================================
else:
    st.subheader("About This Application")
    st.markdown("""
    **Student Dropout Prediction System** is a machine learning prototype
    developed to support student retention analysis at Jaya Jaya Institut.

    **Model:** Random Forest Classifier

    **Predicted classes:**
    - Dropout
    - Enrolled
    - Graduate

    **Available features:**
    - Single student prediction
    - Batch prediction from CSV
    - Class probability display
    - Prediction result export

    **Responsible use:** Model predictions are estimates based on historical
    data. They should be used as one input for student support and review,
    not as automatic or final decisions about students.
    """)
    st.warning(
        "For an early-warning use case, confirm that all model input features "
        "are available at the time the prediction is intended to be made. "
        "Features from later semesters may cause information leakage or make "
        "the model unsuitable for enrollment-time prediction."
    )
