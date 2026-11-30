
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
            "You are an information extraction assistant. "
            "Extract information accurately using the supplied schema. "
            "Do not invent missing information.",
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
            raise HTTPException(
                status_code=422,
                detail="The model response could not be parsed.",
            )

        raw_message = result.get("raw")
        parsed = result.get("parsed")

        if raw_message is None or parsed is None:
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
