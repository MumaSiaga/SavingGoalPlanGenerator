import os
import json
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import httpx

app = FastAPI(title="AI Savings Goal Advisor")

# Enable CORS for frontend testing
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# OpenRouter API key
API_KEY = os.getenv("OPENROUTER_API_KEY")
if not API_KEY:
    raise RuntimeError("OPENROUTER_API_KEY environment variable not set")


async def generate_savings_plan(goal_name: str, target_amount: float, monthly_savings: float, current_savings: float = 0) -> dict:
    """
    Ask AI to generate an optimal savings plan given user's goal and monthly savings,
    with fun and user-friendly advice.
    """
    prompt = f"""
    You are a cheerful, friendly personal finance AI advisor.

    A user wants to reach a savings goal.

    Goal Name: {goal_name}
    Target Amount: {target_amount}
    Current Savings: {0}
    Monthly Savings: {monthly_savings}

    Calculate how many months it will realistically take to reach the goal.
    Provide recommendations to save faster, smarter, or have fun while saving.
    Use a fun, motivational, and friendly tone in your advice.
    
    Return a strictly valid JSON object with:
    - goal_name: string
    - target_amount: float
    - current_savings: float
    - recommended_monthly_saving: float
    - months_needed: int
    - suggestions: list of strings (fun and friendly tips)
    """

    try:
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {API_KEY}"},
                json={
                    "model": "x-ai/grok-4-fast:free",
                    "messages": [{"role": "user", "content": prompt}],
                },
            )
            response.raise_for_status()
            result = response.json()
            content = result.get("choices", [{}])[0].get("message", {}).get("content", "")
            # Clean any markdown code blocks
            cleaned = content.strip().strip("```json").strip("```")
            try:
                return json.loads(cleaned)
            except json.JSONDecodeError:
                raise HTTPException(status_code=500, detail=f"Failed to parse AI response: {cleaned}")
    except httpx.HTTPStatusError as e:
        raise HTTPException(status_code=500, detail=f"API error: {e.response.text}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating savings plan: {e}")


@app.get("/savings_plan/")
async def savings_plan(
    goal_name: str = Query(..., min_length=1),
    target_amount: float = Query(..., gt=0),
    monthly_savings: float = Query(..., gt=0),
    current_savings: float = Query(0, ge=0)
):
    """
    Generate an AI-driven optimal savings plan for a user-defined goal.
    """
    plan = await generate_savings_plan(goal_name, target_amount, monthly_savings, current_savings)
    return JSONResponse(content=plan)


@app.get("/healthcheck", include_in_schema=False)
@app.get("/healthcheck/", include_in_schema=False)
async def healthcheck():
    """
    Simple healthcheck endpoint.
    """
    return JSONResponse(content={"status": "OK"})
