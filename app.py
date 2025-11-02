# app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Set page config
st.set_page_config(
    page_title="Employee Performance Predictor",
    page_icon="📊",
    layout="wide"
)

# Load the saved model and preprocessing objects
@st.cache_resource
def load_model_artifacts():
    try:
        model = joblib.load('model.pkl')
        scaler = joblib.load('scaler.pkl')
        feature_names = joblib.load('features.pkl')
        return model, scaler, feature_names
    except Exception as e:
        st.error(f"Error loading model artifacts: {e}")
        return None, None, None

# Manual encoding function for education
def encode_education(education_background):
    """Manually encode education background using one-hot encoding"""
    education_features = {
        'EdBg_Marketing': 0,
        'EdBg_Medical': 0,
        'EdBg_Other': 0,
        'EdBg_Technical Degree': 0
    }
    
    if education_background == 'Marketing':
        education_features['EdBg_Marketing'] = 1
    elif education_background == 'Medical':
        education_features['EdBg_Medical'] = 1
    elif education_background == 'Other':
        education_features['EdBg_Other'] = 1
    elif education_background == 'Technical Degree':
        education_features['EdBg_Technical Degree'] = 1
    
    return education_features

def encode_department(department):
    """Manually encode department using one-hot encoding"""
    department_features = {
        'Dept_Development': 0,
        'Dept_Finance': 0,
        'Dept_Human Resources': 0,
        'Dept_Research & Development': 0,
        'Dept_Sales': 0
    }
    
    if department == 'Development':
        department_features['Dept_Development'] = 1
    elif department == 'Finance':
        department_features['Dept_Finance'] = 1
    elif department == 'Human Resources':
        department_features['Dept_Human Resources'] = 1
    elif department == 'Research & Development':
        department_features['Dept_Research & Development'] = 1
    elif department == 'Sales':
        department_features['Dept_Sales'] = 1
    
    return department_features

def encode_job_role(job_role):
    """Manually encode job role using one-hot encoding"""
    # All possible job roles based on the error message
    job_role_features = {
        'Role_Data Scientist': 0,
        'Role_Delivery Manager': 0,
        'Role_Developer': 0,
        'Role_Finance Manager': 0,
        'Role_Healthcare Representative': 0,
        'Role_Human Resources': 0,
        'Role_Laboratory Technician': 0,
        'Role_Manager': 0,
        'Role_Manager R&D': 0,
        'Role_Manufacturing Director': 0,
        'Role_Research Director': 0,
        'Role_Research Scientist': 0,
        'Role_Sales Executive': 0,
        'Role_Sales Representative': 0,
        'Role_Senior Developer': 0,
        'Role_Senior Manager R&D': 0,
        'Role_Technical Architect': 0,
        'Role_Technical Lead': 0
    }
    
    role_key = f'Role_{job_role}'
    if role_key in job_role_features:
        job_role_features[role_key] = 1
    
    return job_role_features

# Load artifacts
model, scaler, feature_names = load_model_artifacts()

# Title and description
st.title("🎯 Employee Performance Prediction System")
st.markdown("### INX Future Inc. - Performance Rating Predictor")
st.markdown("---")

# Sidebar for information
with st.sidebar:
    st.header("ℹ️ About")
    st.info(
        """
        This application predicts employee performance ratings based on various factors.
        
        **Performance Ratings:**
        - 2: Good
        - 3: Excellent
        - 4: Outstanding
        
        **Developer:** Stephene Wafula Wanyonyi
        **Project Code:** 10281
        **Assessment ID:** E10901-PR2-V18
        """
    )
    st.markdown("---")
    st.header("📈 Model Info")
    st.success("Model: Decision Tree Classifier (Tuned)")
    
    if feature_names:
        st.write(f"**Total Features:** {len(feature_names)}")
        with st.expander("View All Features"):
            st.write(feature_names)

# Main content
if model is not None:
    st.header("Enter Employee Details")
    
    # Create three columns for input fields
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("📋 Personal Information")
        age = st.number_input(
            "Age", 
            min_value=18, 
            max_value=65, 
            value=30, 
            step=1,
            help="Employee's age in years"
        )
        
        distance_from_home = st.number_input(
            "Distance From Home (km)", 
            min_value=0, 
            max_value=100, 
            value=10, 
            step=1,
            help="Distance from home to workplace in kilometers"
        )
        
        education_background = st.selectbox(
            "Education Background",
            options=['Life Sciences', 'Medical', 'Marketing', 'Technical Degree', 'Human Resources', 'Other'],
            help="Employee's educational background"
        )
        
        emp_education_level = st.selectbox(
            "Education Level",
            options=[1, 2, 3, 4, 5],
            index=2,
            help="1: Below College, 2: College, 3: Bachelor, 4: Master, 5: Doctor"
        )
    
    with col2:
        st.subheader("💼 Work Details")
        
        department = st.selectbox(
            "Department",
            options=['Data Science', 'Sales', 'Development', 'Research & Development', 'Human Resources', 'Finance'],
            help="Employee's current department"
        )
        
        job_role = st.selectbox(
            "Job Role",
            options=[
                'Data Scientist', 'Delivery Manager', 'Developer', 'Finance Manager',
                'Healthcare Representative', 'Human Resources', 'Laboratory Technician',
                'Manager', 'Manager R&D', 'Manufacturing Director', 'Research Director',
                'Research Scientist', 'Sales Executive', 'Sales Representative',
                'Senior Developer', 'Senior Manager R&D', 'Technical Architect', 'Technical Lead'
            ],
            help="Employee's current job role"
        )
        
        emp_hourly_rate = st.slider(
            "Hourly Rate ($)", 
            min_value=30, 
            max_value=100, 
            value=65, 
            step=1,
            help="Employee's hourly compensation rate"
        )
        
        emp_job_involvement = st.select_slider(
            "Job Involvement",
            options=[1, 2, 3, 4],
            value=3,
            help="1: Low, 2: Medium, 3: High, 4: Very High"
        )
    
    with col3:
        st.subheader("📊 Experience & Satisfaction")
        
        num_companies_worked = st.number_input(
            "Number of Companies Worked", 
            min_value=0, 
            max_value=15, 
            value=2, 
            step=1,
            help="Total number of companies the employee has worked for"
        )
        
        total_work_experience = st.number_input(
            "Total Work Experience (Years)", 
            min_value=0, 
            max_value=40, 
            value=5, 
            step=1,
            help="Total years of work experience"
        )
        
        emp_relationship_satisfaction = st.select_slider(
            "Relationship Satisfaction",
            options=[1, 2, 3, 4],
            value=3,
            help="1: Low, 2: Medium, 3: High, 4: Very High"
        )
        
        training_times_last_year = st.number_input(
            "Training Times Last Year", 
            min_value=0, 
            max_value=10, 
            value=2, 
            step=1,
            help="Number of training sessions attended in the last year"
        )
    
    # Predict button
    st.markdown("---")
    predict_col1, predict_col2, predict_col3 = st.columns([1, 2, 1])
    
    with predict_col2:
        predict_button = st.button("🔮 Predict Performance Rating", type="primary", use_container_width=True)
    
    if predict_button:
        try:
            with st.spinner('Analyzing employee data...'):
                # Create base input dictionary with numerical features
                input_data = {
                    'Age': age,
                    'DistanceFromHome': distance_from_home,
                    'EmpEducationLevel': emp_education_level,
                    'EmpHourlyRate': emp_hourly_rate,
                    'EmpJobInvolvement': emp_job_involvement,
                    'NumCompaniesWorked': num_companies_worked,
                    'EmpRelationshipSatisfaction': emp_relationship_satisfaction,
                    'TotalWorkExperienceInYears': total_work_experience,
                    'TrainingTimesLastYear': training_times_last_year
                }
                
                # Add encoded education features
                education_encoded = encode_education(education_background)
                input_data.update(education_encoded)
                
                # Add encoded department features
                department_encoded = encode_department(department)
                input_data.update(department_encoded)
                
                # Add encoded job role features
                job_role_encoded = encode_job_role(job_role)
                input_data.update(job_role_encoded)
                
                # Create DataFrame
                input_df = pd.DataFrame([input_data])
                
                # Ensure all required features are present (add missing features with 0)
                for col in feature_names:
                    if col not in input_df.columns:
                        input_df[col] = 0
                
                # Reorder columns to match training data
                input_df = input_df[feature_names]
                
                # Debug: Show what we're sending
                with st.expander("🔍 Debug: View Input Data"):
                    st.write("**Input DataFrame Shape:**", input_df.shape)
                    st.write("**Expected Features:**", len(feature_names))
                    st.write("**Non-zero Features:**")
                    non_zero = input_df.iloc[0][input_df.iloc[0] != 0]
                    st.write(non_zero)
                
                # Scale the input
                input_scaled = scaler.transform(input_df)
                
                # Make prediction
                prediction = model.predict(input_scaled)[0]
                prediction_proba = model.predict_proba(input_scaled)[0]
                
                # Display results
                st.markdown("---")
                st.header("📊 Prediction Results")
                
                # Create four columns for results
                res_col1, res_col2, res_col3, res_col4 = st.columns(4)
                
                # Define rating information
                rating_labels = {2: "Good", 3: "Excellent", 4: "Outstanding"}
                rating_colors = {2: "🟢", 3: "🔵", 4: "🟣"}
                rating_emoji = {2: "👍", 3: "⭐", 4: "🏆"}
                
                with res_col1:
                    st.metric(
                        "Predicted Rating", 
                        f"{rating_colors.get(int(prediction), '')} {int(prediction)}"
                    )
                
                with res_col2:
                    st.metric(
                        "Performance Level", 
                        f"{rating_emoji.get(int(prediction), '')} {rating_labels.get(int(prediction), 'Unknown')}"
                    )
                
                with res_col3:
                    confidence = max(prediction_proba) * 100
                    st.metric("Confidence", f"{confidence:.1f}%")
                
                with res_col4:
                    st.metric("Department", department)
                
                # Show probability distribution
                st.markdown("---")
                st.subheader("📈 Prediction Probabilities")
                
                # Create probability dataframe
                prob_df = pd.DataFrame({
                    'Rating': ['Good (2)', 'Excellent (3)', 'Outstanding (4)'],
                    'Probability (%)': [prob * 100 for prob in prediction_proba]
                })
                
                # Display as bar chart
                st.bar_chart(prob_df.set_index('Rating'))
                
                # Display as table
                st.dataframe(
                    prob_df.style.format({'Probability (%)': '{:.2f}%'}),
                    use_container_width=True
                )
                
                # Recommendations based on prediction
                st.markdown("---")
                st.subheader("💡 Recommendations")
                
                if prediction == 4:
                    st.success(
                        f"""
                        ### {rating_emoji[4]} Outstanding Performance Predicted!
                        
                        **Key Actions:**
                        - 🎖️ **Recognize & Reward:** Acknowledge exceptional contribution publicly
                        - 👔 **Leadership Track:** Consider for senior roles and strategic projects
                        - 🎓 **Mentorship Role:** Leverage expertise to coach other team members
                        - 💼 **Retention Focus:** Ensure competitive compensation and growth opportunities
                        - 🚀 **Stretch Assignments:** Provide challenging projects to maintain engagement
                        
                        **Profile Summary:**
                        - Department: {department}
                        - Role: {job_role}
                        - Experience: {total_work_experience} years
                        - Education Level: {emp_education_level}
                        - Hourly Rate: ${emp_hourly_rate}
                        """
                    )
                elif prediction == 3:
                    st.info(
                        f"""
                        ### {rating_emoji[3]} Excellent Performance Predicted!
                        
                        **Key Actions:**
                        - ✅ **Maintain Momentum:** Continue current support and engagement strategies
                        - 📚 **Development Opportunities:** Offer targeted training and skill enhancement
                        - 🎯 **Goal Setting:** Establish clear path to outstanding performance
                        - 🤝 **Cross-functional Projects:** Expose to diverse experiences
                        - 📊 **Regular Feedback:** Maintain consistent performance reviews
                        
                        **Profile Summary:**
                        - Department: {department}
                        - Role: {job_role}
                        - Experience: {total_work_experience} years
                        - Education Level: {emp_education_level}
                        - Hourly Rate: ${emp_hourly_rate}
                        """
                    )
                else:  # prediction == 2
                    st.warning(
                        f"""
                        ### {rating_emoji[2]} Good Performance Predicted
                        
                        **Key Actions:**
                        - 👨‍🏫 **Coaching & Support:** Assign mentor for guided development
                        - 🎯 **Clear Objectives:** Set specific, measurable performance goals
                        - 📖 **Skill Development:** Identify and address skill gaps through training
                        - 🔄 **Frequent Check-ins:** Implement bi-weekly 1-on-1 meetings
                        - 🛠️ **Resource Allocation:** Ensure employee has necessary tools and support
                        - 💬 **Open Communication:** Create safe space for discussing challenges
                        
                        **Profile Summary:**
                        - Department: {department}
                        - Role: {job_role}
                        - Experience: {total_work_experience} years
                        - Education Level: {emp_education_level}
                        - Training: {training_times_last_year} sessions last year
                        """
                    )
                
                # Additional insights
                st.markdown("---")
                st.subheader("📋 Employee Profile Summary")
                
                summary_col1, summary_col2 = st.columns(2)
                
                with summary_col1:
                    st.write("**Demographics & Background:**")
                    st.write(f"- Age: {age} years")
                    st.write(f"- Education: {education_background}")
                    st.write(f"- Education Level: {emp_education_level}")
                    st.write(f"- Commute Distance: {distance_from_home} km")
                
                with summary_col2:
                    st.write("**Work Experience:**")
                    st.write(f"- Total Experience: {total_work_experience} years")
                    st.write(f"- Companies Worked: {num_companies_worked}")
                    st.write(f"- Current Department: {department}")
                    st.write(f"- Job Role: {job_role}")
                
                st.write("**Engagement & Satisfaction:**")
                col_a, col_b, col_c, col_d = st.columns(4)
                
                satisfaction_labels = {1: "Low", 2: "Medium", 3: "High", 4: "Very High"}
                
                col_a.metric("Hourly Rate", f"${emp_hourly_rate}")
                col_b.metric("Job Involvement", satisfaction_labels[emp_job_involvement])
                col_c.metric("Relationship Sat.", satisfaction_labels[emp_relationship_satisfaction])
                col_d.metric("Training Sessions", training_times_last_year)
                
        except Exception as e:
            st.error(f"⚠️ Error making prediction: {e}")
            with st.expander("Show Error Details"):
                st.exception(e)
                st.write("**Feature Names Expected:**")
                st.write(feature_names)
                if 'input_df' in locals():
                    st.write("**Input Data Columns:**")
                    st.write(list(input_df.columns))
                    st.write("**Missing Features:**")
                    missing = set(feature_names) - set(input_df.columns)
                    st.write(missing)

else:
    st.error("⚠️ Model artifacts not found. Please ensure all required files are in the same directory as the app.")
    st.info(
        """
        **Required files:**
        - ✅ Decision_tree_tuned.pkl
        - ✅ scaler.pkl
        - ✅ feature_names.pkl
        
        **Note:** Encoding is performed manually - no encoder files needed!
        """
    )

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: gray;'>
        <p><b>Employee Performance Analysis | INX Future Inc.</b></p>
        <p>Project Code: 10281 | Assessment ID: E10901-PR2-V18</p>
        <p>Developed by: Stephene Wafula Wanyonyi</p>
    </div>
    """,
    unsafe_allow_html=True
)
    
    