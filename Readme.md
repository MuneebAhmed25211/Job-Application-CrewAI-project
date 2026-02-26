# News Digest Crew

AI-powered job application generator built with CrewAI.

## What it does
Give the job title, company name, your personal experience and job description and it'll give you personal cover letter tailored according to you

## Tech
Python, CrewAI, Groq (llama-3.3-70b), SerperDevTool

## Run
pip install crewai crewai-tools litellm python-dotenv groq
# Add GROQ_API_KEY and SERPER_API_KEY to .env
python crew.py
screamlit run app.py