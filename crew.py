
import os
from typing import List
from crewai import Agent, Crew, Process, Task, LLM
from crewai.project import CrewBase, agent, crew, task
from crewai_tools import SerperDevTool, ScrapeWebsiteTool, FileWriterTool, FileReadTool
from pydantic import BaseModel, Field
from dotenv import load_dotenv
import time
_ = load_dotenv()
from instructor import from_openai, Mode
def slow_down(): time.sleep(15)
llm = LLM(
    model="groq/llama-3.1-8b-instant",
    temperature=0.0,
    max_tokens=120,   # very low → almost never hits TPM limit
)
# ── Pydantic Models ──────────────────────────────────────────

class CompanyResearch(BaseModel):
    company_name: str = Field(...,
        description="Name of the company")
    industry: str = Field(...,
        description="Industry the company operates in")
    culture_and_values: str = Field(...,
        description="Company culture, mission and core values")
    recent_news: str = Field(...,
        description="Recent news or developments about the company")
    why_work_here: str = Field(...,
        description="Key reasons this company is appealing to work for")

class TailoredResume(BaseModel):
    job_title: str = Field(...,
        description="The job title being applied for")
    summary: str = Field(...,
        description="Professional summary tailored to this specific role")
    key_skills: List[str] = Field(...,
        description="Top skills that match the job description keywords")
    experience: str = Field(...,
        description="Work experience rewritten to highlight relevant points")
    education: str = Field(...,
        description="Education section of the resume")

class CoverLetter(BaseModel):
    hiring_manager: str = Field(...,
        description="Name of hiring manager if found, else 'Hiring Manager'")
    opening_paragraph: str = Field(...,
        description="Strong opening that mentions the role and company")
    body_paragraph: str = Field(...,
        description="Why you are a great fit connecting your background to the role")
    closing_paragraph: str = Field(...,
        description="Call to action and professional closing")
    full_letter: str = Field(...,
        description="The complete cover letter as one formatted string")

class InterviewQA(BaseModel):
    question: str = Field(...,
        description="Likely interview question for this specific role")
    answer: str = Field(...,
        description="Strong tailored answer using the STAR method where relevant")
    what_they_are_testing: str = Field(...,
        description="What skill or quality the interviewer is really evaluating")

class InterviewPrep(BaseModel):
    items: List[InterviewQA] = Field(...,
        description="List of 8-10 interview questions with answers")


# ── Crew Class ───────────────────────────────────────────────

@CrewBase
class TheJobApplicationCrew():
    """Crew that researches companies, tailors resumes,
    writes cover letters and prepares interview questions."""

    agents_config = 'config/agents.yaml'   # ← points to your YAML
    tasks_config  = 'config/tasks.yaml'    # ← points to your YAML

    # ── Agents ──────────────────────────────────────────────

    @agent
    def company_researcher(self) -> Agent:
        slow_down()
        return Agent(
            config=self.agents_config['company_researcher'],
            tools=[SerperDevTool(), ScrapeWebsiteTool()],
            llm=llm,
            allow_delegation=False,
            max_iter=3,
            max_rpm=1,
            verbose=True
        )

    @agent
    def resume_tailor(self) -> Agent:
        slow_down()
        return Agent(
            config=self.agents_config['resume_tailor'],
            tools=[FileReadTool(), FileWriterTool()],
            llm=llm,
            allow_delegation=False,
            max_iter=3,
            max_rpm=1,
            verbose=True
        )

    @agent
    def cover_letter_writer(self) -> Agent:
        slow_down()
        return Agent(
            config=self.agents_config['cover_letter_writer'],
            llm=llm,
            allow_delegation=False,
            max_iter=3,
            max_rpm=1,
            verbose=True
        )

    @agent
    def interview_coach(self) -> Agent:
        slow_down()
        return Agent(
            config=self.agents_config['interview_coach'],
            llm=llm,
            allow_delegation=False,
            max_iter=3,
            max_rpm=1,
            verbose=True
        )

    # ── Tasks ────────────────────────────────────────────────

    @task
    def research_company(self) -> Task:
        return Task(
            config=self.tasks_config['research_company'],
            agent=self.company_researcher(),
            output_json=CompanyResearch
        )

    @task
    def tailor_resume(self) -> Task:
        return Task(
            config=self.tasks_config['tailor_resume'],
            agent=self.resume_tailor(),
            output_json=TailoredResume
        )

    @task
    def write_cover_letter(self) -> Task:
        return Task(
            config=self.tasks_config['write_cover_letter'],
            agent=self.cover_letter_writer(),
            context=[self.research_company(), self.tailor_resume()],
            output_json=CoverLetter
        )

    @task
    def prepare_interview_prep(self) -> Task:
        return Task(
            config=self.tasks_config['prepare_interview_prep'],
            agent=self.interview_coach(),
            context=[self.research_company(), self.tailor_resume()],
            output_json=InterviewPrep
        )

    # ── Crew ─────────────────────────────────────────────────

    @crew
    def jobapplicationcrew(self) -> Crew:
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=True,
            planning=False,
            max_rpm=1
        )


# ── Entry Point ──────────────────────────────────────────────

if __name__ == "__main__":
    from datetime import datetime

    inputs = {
        "job_title":        "Data Analyst",
        "company_name":     "Google",
        "job_description":  "We are looking for a data analyst...",
        "your_background":  "3 years Python, SQL, Power BI...",
        "current_date":     datetime.now().strftime("%Y-%m-%d"),
    }

    crew = TheJobApplicationCrew()
    result = crew.jobapplicationcrew().kickoff(inputs=inputs)
    print(result)


