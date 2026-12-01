
import os
import time
import json
import asyncio

from fastapi import HTTPException
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from app.schemas import (
    SupportTicketExtraction,
    CandidateProfileExtraction,
)

# Lab 14 - Multi-Turn Chat Model Configuration

LLM_MODEL_NAME = os.getenv("OLLAMA_MODEL", "llama3.2:1b")


def _build_chat_model(temperature=0.3, max_tokens=1024):
    return ChatOllama(
        model=LLM_MODEL_NAME,
        base_url=os.getenv(
            "OLLAMA_BASE_URL",
            "http://host.docker.internal:11434",
        ),
        temperature=temperature,
        num_predict=max_tokens,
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



# Lab 13 - Real-Time SSE Token Streaming

async def stream_chat_events(request, current_user_id):
    from app.database import SessionLocal
    from app.models import GenAITokenLog

    db = SessionLocal()

    start_time = time.perf_counter()
    first_token_time = None
    total_chunks = 0
    response_text = ""

    model_name = os.getenv("OLLAMA_MODEL", "llama3.2:1b")

    prompt = ChatPromptTemplate.from_messages([
        ("system", "{system_prompt}"),
        ("human", "{user_prompt}"),
    ])

    llm = ChatOllama(
        model=model_name,
        base_url=os.getenv(
            "OLLAMA_BASE_URL",
            "http://host.docker.internal:11434",
        ),
        temperature=request.temperature,
        num_predict=1024,
        streaming=True,
    )

    chain = prompt | llm

    try:
        async for chunk in chain.astream({
            "system_prompt": request.system_prompt,
            "user_prompt": request.prompt,
        }):
            content = chunk.content

            if not isinstance(content, str) or not content:
                continue

            if first_token_time is None:
                first_token_time = time.perf_counter()

            total_chunks += 1
            response_text += content

            event_data = {
                "type": "token",
                "content": content,
            }

            yield f"data: {json.dumps(event_data)}\n\n"

        end_time = time.perf_counter()

        ttft_ms = (
            round((first_token_time - start_time) * 1000, 2)
            if first_token_time is not None
            else 0
        )

        total_latency_ms = round(
            (end_time - start_time) * 1000, 2
        )

        # Approximate token counts from generated text.
        completion_tokens = len(response_text.split())
        prompt_tokens = len(request.prompt.split())
        total_tokens = prompt_tokens + completion_tokens

        log = GenAITokenLog(
            user_id=current_user_id,
            endpoint="/genai/chat/stream",
            model_name=model_name,
            extraction_type="chat_stream",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_ms=total_latency_ms,
        )

        db.add(log)
        db.commit()

        done_data = {
            "type": "done",
            "ttft_ms": ttft_ms,
            "total_latency_ms": total_latency_ms,
            "total_chunks": total_chunks,
        }

        yield f"data: {json.dumps(done_data)}\n\n"
        yield "data: [DONE]\n\n"

    except asyncio.CancelledError:
        db.rollback()
        raise

    except Exception as exc:
        db.rollback()

        error_data = {
            "type": "error",
            "message": str(exc),
        }

        yield f"data: {json.dumps(error_data)}\n\n"

    finally:
        db.close()
