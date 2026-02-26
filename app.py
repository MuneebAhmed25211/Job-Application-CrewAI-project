#--Streamlit--

import streamlit as st
from datetime import datetime
from crew import TheJobApplicationCrew

st.set_page_config(page_title="Job Application Assistant", page_icon="🚀")

st.title("🚀 Job Application Assistant")
st.markdown("*Let AI research the company, tailor your resume, write your cover letter, and prepare your interview — automatically.*")

st.divider()

col1, col2 = st.columns(2)

with col1:
    job_title    = st.text_input("Job Title", placeholder="e.g. Data Analyst")
    company_name = st.text_input("Company Name", placeholder="e.g. Google")

with col2:
    job_description = st.text_area("Paste Job Description", height=150,
                                    placeholder="Copy and paste the full job posting here...")

your_background = st.text_area("Your Background & Skills", height=120,
                                placeholder="e.g. 3 years Python, SQL, Power BI. BSc Computer Science...")

st.divider()

if st.button("✨ Generate My Application", use_container_width=True):
    # Validate all fields filled
    if not all([job_title, company_name, job_description, your_background]):
        st.error("Please fill in all four fields before running.")
    else:
        with st.spinner("🤖 Agents are working... this takes 3-4 minutes"):
            inputs = {
                "job_title":        job_title,
                "company_name":     company_name,
                "job_description":  job_description,
                "your_background":  your_background,
                "current_date":     datetime.now().strftime("%Y-%m-%d"),
            }
            try:
                crew_instance = TheJobApplicationCrew()
                result = crew_instance.jobapplicationcrew().kickoff(inputs=inputs)

                st.success("✅ Done! Your application materials are ready.")
                st.divider()

                # Display the final result
                st.subheader("📄 Results")
                st.markdown(str(result))

            except Exception as e:
                st.error(f"Something went wrong: {str(e)}")
                st.info("Check your API keys in the .env file and try again.")