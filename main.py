from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import google.generativeai as genai
from typing import List, Union
import datetime
import json
import os
from dotenv import load_dotenv
load_dotenv()


genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# ---------- Dummy LLM function (replace with actual call e.g., Gemini, GPT, etc.) ----------
def assessment_with_ai(prompt: str) -> str:
    model = genai.GenerativeModel('gemini-1.5-pro')
    messages = [{"role": "user", "parts": prompt}]
    response = model.generate_content(messages)
    return response.text

# ---------- App setup ----------
app = FastAPI()

# ---------- Models ----------
class ResponseItem(BaseModel):
    question: str
    answer: Union[str, List[str]]

class UserInfo(BaseModel):
    Name: str
    Company_Name: str
    About: str
    Email: str
    Domain: str
    Data_Team_Size: str
    AI_Team_Size: str
    Organization_Size: str
    Annual_Revenue: str
    Customer_Type: str
    Data_Volume: str
    Tech_Integration_Duration: str
    AI_Leadership_Support: str
    Primary_Data_Usage: str
    Business_Priorities: List[str]

class RecommendationRequest(BaseModel):
    user_info: UserInfo
    response_data: List[ResponseItem]
    total_score: int

# ---------- Maturity Level Mapping ----------
maturity_levels = [
    { "min": 0, "max": 37, "level": "Beginner - Early Stages" },
    { "min": 38, "max": 56, "level": "Explorer - Developing Capabilities" },
    { "min": 57, "max": 75, "level": "Practitioner - Functionally Mature" },
    { "min": 76, "max": 94, "level": "Strategist - Ahead of the Curve" },
    { "min": 95, "max": 120, "level": "Leader - At the Cutting Edge" }
]

def get_maturity_level(score: int) -> str:
    for item in maturity_levels:
        if item["min"] <= score <= item["max"]:
            return item["level"]
    return "Undefined"

# ---------- Endpoint ----------
@app.post("/generate-report/")
async def generate_report(payload: RecommendationRequest):
    try:
        user = payload.user_info
        responses = payload.response_data
        total_score = payload.total_score
        maturity_level = get_maturity_level(total_score)
        formatted_date = datetime.datetime.now().strftime("%Y/%m/%d")

        response_json = json.dumps(
            [r.dict() for r in responses],
            indent=2,
            ensure_ascii=False
        )
        priorities = ", ".join(user.Business_Priorities) if user.Business_Priorities else "Not specified"

        # ---------- Prompt Construction ----------
        prompt_text = f"""
As of {formatted_date}, the organization '{user.Company_Name}' operates in the '{user.Domain}' domain, 
and is described as: '{user.About}'. The organization has achieved a total maturity score of {total_score}, 
classified as '{maturity_level}'. They report a data team size of '{user.Data_Team_Size}' and an AI team size of '{user.AI_Team_Size}'. 
Their organization size is '{user.Organization_Size}', and their annual revenue falls under the category: '{user.Annual_Revenue}'. 
They primarily serve: '{user.Customer_Type}', handle daily data volumes of '{user.Data_Volume}', 
and have been integrating technology into their business for '{user.Tech_Integration_Duration}'. 
AI leadership commitment is rated as: '{user.AI_Leadership_Support}', and their primary use of data focuses on 
'{user.Primary_Data_Usage}'. Key business priorities for the next 1-3 years include: {priorities}.

Here are the organization's Data & AI maturity assessment responses in JSON format:
{response_json}
"""

        main_instruction = f"""
As of {formatted_date}, your task as a skilled Data & AI Consultant and Audit expert is to create a comprehensive report focusing on the organization's Data & AI maturity. 
Ensure that the report consists of the following sections, each designed to provide actionable insights for improvement based on industry standards and comparisons. 
Structure the report with a focus on analytical pointers, strengths, and weaknesses.

### Overview
Provide an analytical summary of the organization's Data & AI capabilities in the form of pointers:
1. Summarize the maturity score and classify it as 'beginner', 'intermediate', or 'advanced' relative to the domain.
2. Describe alignment with stated business priorities.
3. Highlight primary drivers behind their maturity score.
4. Identify operational or technical dependencies hindering AI adoption.
5. Pinpoint growth potential areas (e.g., literacy, automation).

### '{user.Company_Name}' vs Industry
Compare with industry standards:
1. Benchmark maturity with domain leaders.
2. Compare generative AI and analytics adoption trends.
3. Assess data-driven decision-making practices.
4. Show examples of higher compliance/scalability.
5. Highlight unique strengths or edges.

### Current State Analysis
Detailed evaluation across five aspects with strengths and weaknesses:
1. **Analytics Maturity**
2. **Data Engineering Practices**
3. **Data Governance Framework**
4. **Data-Driven Culture**
5. **Generative AI Adoption**

### Recommendations & Actionable Next Steps
Short-Term (0–6 months), Medium-Term (6–24 months), Long-Term (>24 months)

### Industry Insights
Latest trends and innovations in the {user.Domain} industry.

### Quick Actions (within 3 months)
3–5 tactical suggestions to improve maturity.
"""

        full_prompt = prompt_text + "\n\n" + main_instruction

        # ---------- LLM Call ----------
        result = assessment_with_ai(full_prompt)

        return {
            "user_info": user.dict(),
            "assessment_result": result
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
