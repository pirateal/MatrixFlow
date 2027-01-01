import pytest

from hypercloud_ai.autonomy import evaluate_action
from hypercloud_ai.model_catalogue import search_models


def test_bounded_research_is_autonomous():
    decision = evaluate_action("run_bounded_benchmark")
    assert decision.allowed
    assert not decision.requires_approval


def test_deployment_requires_approval():
    decision = evaluate_action("deploy_service")
    assert not decision.allowed
    assert decision.requires_approval


def test_unknown_action_is_denied_by_default():
    decision = evaluate_action("arbitrary_shell")
    assert not decision.allowed
    assert decision.requires_approval


def test_model_search_limit_is_validated_without_network():
    with pytest.raises(ValueError):
        search_models(limit=0)
