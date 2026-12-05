
import pytest
from pydantic import ValidationError

from app.schemas import (
    SupportTicketExtraction,
    CandidateProfileExtraction,
    ExtractionRequest,
)


def test_valid_support_ticket():
    ticket = SupportTicketExtraction(
        customer_name="John",
        category="billing",
        priority="high",
        sentiment="frustrated",
        summary="Customer was charged twice.",
        action_items=["Review payment", "Issue refund"],
    )

    assert ticket.category == "billing"
    assert ticket.priority == "high"
    assert len(ticket.action_items) == 2


def test_invalid_support_ticket_priority():
    with pytest.raises(ValidationError):
        SupportTicketExtraction(
            customer_name="John",
            category="billing",
            priority="urgent",
            sentiment="frustrated",
            summary="Duplicate charge",
            action_items=["Review payment"],
        )


def test_valid_candidate_profile():
    candidate = CandidateProfileExtraction(
        full_name="Jane Doe",
        total_years_experience=4.5,
        primary_skills=["Python", "SQL"],
        highest_education="Bachelor's",
        recommended_track="data_engineering",
    )

    assert candidate.total_years_experience == 4.5
    assert "Python" in candidate.primary_skills


def test_negative_candidate_experience():
    with pytest.raises(ValidationError):
        CandidateProfileExtraction(
            full_name="Jane Doe",
            total_years_experience=-2,
            primary_skills=["Python"],
            recommended_track="backend_platform",
        )


def test_extraction_request_defaults():
    request = ExtractionRequest(
        raw_text="Please investigate my duplicate payment."
    )

    assert request.extraction_type == "support_ticket"
    assert request.temperature == 0.0
    assert request.max_tokens == 512
