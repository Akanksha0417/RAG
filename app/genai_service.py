
import os
import time

from fastapi import HTTPException
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from app.schemas import (
    SupportTicketExtraction,
    CandidateProfileExtraction,
)


def _get_extraction_llm(temperature: float, max_tokens: int):
    return ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "llama3.2:1b"),
        base_url=os.getenv(
            "OLLAMA_BASE_URL",
            "http://host.docker.internal:11434",
        ),
        temperature=temperature,
        num_predict=max_tokens,
    )


def extract_structured_data(request):
    start_time = time.perf_counter()

    schemas = {
        "support_ticket": SupportTicketExtraction,
        "candidate_profile": CandidateProfileExtraction,
    }

    target_schema = schemas[request.extraction_type]


    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a precise information extraction assistant. "
            "Return data matching the supplied schema exactly. "
            "For full_name, return the person's complete name as a string. "
            "For total_years_experience, return a number. "
            "For primary_skills, return a list of strings. "
            "For highest_education, return the education qualification "
            "as a plain string when mentioned. For example: "
            "Bachelor's degree in Computer Science. "
            "If education is not mentioned, return null. "
            "Never return an empty object for highest_education. "
            "For recommended_track, select one allowed value. "
            "Do not invent missing information. "
            "Return no explanations or Markdown."
        ),
        ("human", "{raw_text}"),
    ])


    try:
        llm = _get_extraction_llm(
            temperature=request.temperature,
            max_tokens=request.max_tokens,
        )

        structured_llm = llm.with_structured_output(
            target_schema,
            include_raw=True,
        )

        result = (prompt | structured_llm).invoke(
            {"raw_text": request.raw_text}
        )

        if result.get("parsing_error"):
            print(
                "Structured output parsing error:",
                repr(result["parsing_error"]),
            )

        raw_message = result.get("raw")
        parsed = result.get("parsed")

        if raw_message is None or parsed is None:
            print("RAW MODEL RESPONSE:", repr(raw_message))
            print("PARSED MODEL RESPONSE:", repr(parsed))
            print(
                "PARSING ERROR:",
                repr(result.get("parsing_error")),
            )

            raise HTTPException(
                status_code=422,
                detail="The model returned no valid structured extraction.",
            )

        usage = getattr(raw_message, "usage_metadata", None)

        if not usage:
            raise HTTPException(
                status_code=502,
                detail="The model did not provide token usage metadata.",
            )

        return {
            "extraction_type": request.extraction_type,
            "extracted_data": parsed.model_dump(),
            "telemetry": {
                "model_used": os.getenv("OLLAMA_MODEL", "llama3.2:1b"),
                "prompt_tokens": usage["input_tokens"],
                "completion_tokens": usage["output_tokens"],
                "total_tokens": usage["total_tokens"],
                "latency_ms": round(
                    (time.perf_counter() - start_time) * 1000, 2
                ),
            },
        }

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Structured extraction failed: {str(exc)}",
        )
