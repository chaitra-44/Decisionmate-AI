import os
import json
import uuid
from google import genai
from google.genai import types
from dotenv import load_dotenv
from schemas import VerdictResponse

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL_ID = "gemini-2.5-flash"

def _call_agent(system_instruction: str, user_prompt: str) -> dict:
    response = client.models.generate_content(
        model=MODEL_ID,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            temperature=0.4,
        ),
    )
    return json.loads(response.text)

async def run_verdict_pipeline(problem: str, processed_data: str) -> VerdictResponse:
    session_id = str(uuid.uuid4())[:8]

    # 1. Analyst Agent
    analyst_out = _call_agent(
        "You are the Analyst Agent. Diagnose root causes rapidly and propose strategic hypotheses.",
        f'Problem: {problem}\nData: {processed_data}\nReturn JSON with keys: "key_claims" (list of strings), "reasoning" (string), "confidence_score" (int 0-100).'
    )

    # 2. Evidence Checker Agent
    evidence_out = _call_agent(
        "You are the Evidence Checker Agent. Only trust hard numbers, facts, and logs in the data.",
        f'Problem: {problem}\nData: {processed_data}\nAnalyst Claims: {json.dumps(analyst_out)}\nReturn JSON with keys: "key_claims" (list of verified facts), "reasoning" (string), "confidence_score" (int 0-100).'
    )

    # 3. Critic Agent
    critic_out = _call_agent(
        "You are the Critic Agent. Be skeptical, expose weak assumptions, and highlight conflicts.",
        f'Problem: {problem}\nAnalyst: {json.dumps(analyst_out)}\nEvidence: {json.dumps(evidence_out)}\nReturn JSON with keys: "key_claims" (list of objections), "reasoning" (string), "confidence_score" (int 0-100), "disagreements" (list of objects with keys: "topic", "analyst_view", "evidence_view", "critic_objection", "resolution").'
    )

    # 4. Decision Maker Agent
    decision_out = _call_agent(
        "You are the Decision Maker Agent. Synthesize conflicting agent findings into a balanced, actionable verdict.",
        f'Problem: {problem}\nAnalyst: {json.dumps(analyst_out)}\nEvidence: {json.dumps(evidence_out)}\nCritic: {json.dumps(critic_out)}\nReturn JSON with keys: "agent_summary": {{"key_claims": [str], "reasoning": str, "confidence_score": int}}, "final_verdict": {{"main_finding": str, "recommended_action": [str], "supporting_evidence": [str], "alternative_explanations": [str], "risks": [str], "missing_information": [str], "overall_confidence": int}}.'
    )

    return VerdictResponse(
        session_id=session_id,
        problem_statement=problem,
        extracted_data_summary=processed_data[:500] + ("..." if len(processed_data) > 500 else ""),
        agents=[
            {"agent_name": "Analyst", "role": "Root Cause & Hypothesis", "key_claims": analyst_out.get("key_claims", []), "reasoning": analyst_out.get("reasoning", ""), "confidence_score": analyst_out.get("confidence_score", 70)},
            {"agent_name": "Evidence Checker", "role": "Data Verification", "key_claims": evidence_out.get("key_claims", []), "reasoning": evidence_out.get("reasoning", ""), "confidence_score": evidence_out.get("confidence_score", 75)},
            {"agent_name": "Critic", "role": "Adversarial Review", "key_claims": critic_out.get("key_claims", []), "reasoning": critic_out.get("reasoning", ""), "confidence_score": critic_out.get("confidence_score", 80)},
            {"agent_name": "Decision Maker", "role": "Final Synthesis", "key_claims": decision_out["agent_summary"].get("key_claims", []), "reasoning": decision_out["agent_summary"].get("reasoning", ""), "confidence_score": decision_out["agent_summary"].get("confidence_score", 85)},
        ],
        disagreements=critic_out.get("disagreements", []),
        final_verdict=decision_out["final_verdict"],
    )