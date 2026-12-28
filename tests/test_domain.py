import pytest
from pydantic import ValidationError

from ageml.domain import Binding, ParameterKey

KEY = ParameterKey(node_id="n", candidate_id="c@1", name="p")


@pytest.mark.parametrize("value", [True, 1, 1.0, "1", None, (0, 1), (0.0, ("a", None))])
def test_values_round_trip_with_their_exact_types(value: object) -> None:
    binding = Binding.model_validate({"key": KEY, "value": value})
    recovered = Binding.model_validate_json(binding.canonical_payload())
    assert recovered == binding
    assert repr(recovered.value) == repr(value)


def test_equal_looking_values_of_different_types_have_distinct_identities() -> None:
    prints = {Binding(key=KEY, value=value).fingerprint for value in (True, 1, 1.0, "1")}
    assert len(prints) == 4


def test_records_are_immutable_and_reject_mutable_or_unknown_content() -> None:
    with pytest.raises(ValidationError):
        KEY.name = "other"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        Binding.model_validate({"key": KEY, "value": {"a": 1}})
    with pytest.raises(ValidationError):
        Binding.model_validate({"key": KEY, "value": 1, "extra": 2})
    with pytest.raises(ValidationError):
        Binding.model_validate({"key": KEY, "value": float("nan")})
