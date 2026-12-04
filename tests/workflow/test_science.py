import pytest
from pydantic import ValidationError

from helixforge.models import Candidate, ToolResult
from helixforge.science import assess, prepare_target, sequence_identity


def test_generic_target_and_length_constraints(campaign):
    data = campaign.model_dump()
    data["label"] = "any-lab-target"
    data["target"]["accession"] = None
    generic = type(campaign).model_validate(data)
    assert generic.label == "any-lab-target"
    assert generic.target.accession is None
    data = campaign.model_dump()
    data["lengths"] = [101, 20]
    with pytest.raises(ValidationError, match="Allowed length"):
        type(campaign).model_validate(data)


def test_legacy_submission_limit_maps_to_selection_limit(campaign):
    data = campaign.model_dump(mode="json")
    data["policy"].pop("selection_limit", None)
    data["policy"]["submission_limit"] = 7
    spec = type(campaign).model_validate(data)
    assert spec.policy.selection_limit == 7


def test_nonfinite_metrics_and_duplicate_ids_rejected():
    with pytest.raises(ValidationError):
        Candidate(id="bad", sequence="A" * 60, metrics={"score": float("nan")})
    with pytest.raises(ValidationError):
        ToolResult(
            candidates=[
                Candidate(id="same", sequence="A" * 60),
                Candidate(id="same", sequence="G" * 60),
            ]
        )


def test_diversity_and_missing_evidence(campaign):
    candidates = [
        Candidate(
            id="one",
            sequence="A" * 60,
            metrics={"synthetic_score": 0.9},
            metric_sources={"synthetic_score": "evaluator@fixture"},
        ),
        Candidate(
            id="two",
            sequence="A" * 59 + "G",
            metrics={"synthetic_score": 0.8},
            metric_sources={"synthetic_score": "evaluator@fixture"},
        ),
        Candidate(id="missing", sequence="G" * 60),
    ]
    result, selected = assess([item.model_dump() for item in candidates], campaign)
    assert selected == ["one"]
    assert any("Redundant" in reason for reason in result[1]["rejection_reasons"])
    assert any("Missing" in reason for reason in result[2]["rejection_reasons"])
    assert sequence_identity("A" * 40, "A" * 60) == pytest.approx(40 / 60)


def test_wrong_metric_provider_does_not_pass(campaign):
    candidate = Candidate(
        id="one",
        sequence="A" * 60,
        metrics={"synthetic_score": 0.9},
        metric_sources={"synthetic_score": "different-predictor"},
    )
    _, selected = assess([candidate.model_dump()], campaign)
    assert not selected


def test_missing_structure_is_explicit(campaign, tmp_path):
    report = prepare_target(campaign, tmp_path)
    assert "No target geometry was assessed." in report["warnings"]


def test_target_hotspot_numbering_and_sequence_mapping(campaign, tmp_path):
    pdb = tmp_path / "input.pdb"
    pdb.write_text(
        "ATOM      1  CA  ALA A  10      10.000  10.000  10.000  1.00 90.00           C  \n"
        "ATOM      2  CA  ALA A  11      11.000  10.000  10.000  1.00 90.00           C  \n"
        "TER\nEND\n"
    )
    campaign.target.chains = ["A"]
    campaign.target.structure = str(pdb)
    campaign.target.hotspots = ["A10"]
    report = prepare_target(campaign, tmp_path)
    assert "A10" in report["mapping"]
    campaign.target.hotspots = ["A12"]
    with pytest.raises(ValueError, match="Unmapped hotspot"):
        prepare_target(campaign, tmp_path)


def test_vhh_requires_format_and_cdr_evidence(campaign):
    campaign = type(campaign).model_validate(
        campaign.model_dump()
        | {
            "label": "TNFR1",
            "modality": "VHH",
            "lengths": [100, 150],
            "target": {
                "name": "synthetic",
                "accession": "P19438-1",
                "start": 1,
                "end": 211,
                "sequence": "A" * 211,
            },
            "policy": {},
            "evaluators": ["numbering"],
        }
    )
    candidate = Candidate(id="vhh", sequence="A" * 120)
    _, selected = assess([candidate.model_dump()], campaign)
    assert not selected
    candidate.cdr_sequence = "G" * 30
    candidate.metrics["vhh_format_valid"] = 1
    candidate.metric_sources["vhh_format_valid"] = "numbering@fixture"
    _, selected = assess([candidate.model_dump()], campaign)
    assert selected == ["vhh"]
