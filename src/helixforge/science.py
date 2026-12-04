"""Input mapping, explicit computational filters, and diversity selection."""

import shutil
from pathlib import Path

from Bio.Align import PairwiseAligner
from Bio.PDB import MMCIFParser, PDBParser
from Bio.SeqUtils import seq1

from helixforge.files import file_hash, write_json
from helixforge.models import Campaign, Candidate, Threshold


def prepare_target(spec: Campaign, folder: Path) -> dict:
    target = spec.target
    report = {
        "accession": target.accession,
        "start": target.start,
        "end": target.end,
        "sequence": target.sequence,
        "mapping": {},
        "warnings": [
            "Target sequence identity must be verified against the intended construct.",
            "Glycan accessibility, membrane orientation and biological assembly need review.",
        ],
    }
    if not target.structure:
        report["warnings"].append("No target geometry was assessed.")
    else:
        source = Path(target.structure).resolve()
        if not source.is_file():
            raise ValueError(f"Missing target structure: {source}")
        parser = (
            MMCIFParser(QUIET=True)
            if source.suffix.lower()
            in (
                ".cif",
                ".mmcif",
            )
            else PDBParser(QUIET=True)
        )
        structure = parser.get_structure("target", source)
        model = next(structure.get_models())
        aligner = PairwiseAligner(mode="global")
        aligner.match_score, aligner.mismatch_score = 2, -2
        aligner.open_gap_score, aligner.extend_gap_score = -5, -0.5
        for chain_id in target.chains:
            if chain_id not in model:
                raise ValueError(f"Structure does not contain chain {chain_id}")
            residues = [
                residue
                for residue in model[chain_id]
                if residue.id[0] == " " and seq1(residue.resname, undef_code="X") != "X"
            ]
            if not residues:
                raise ValueError(f"Chain {chain_id} has no standard protein residues")
            sequence = "".join(seq1(residue.resname) for residue in residues)
            alignment = aligner.align(target.sequence, sequence)[0]
            mapping = {}
            for ref_block, query_block in zip(*alignment.aligned, strict=True):
                for ref, query in zip(range(*ref_block), range(*query_block), strict=True):
                    if target.sequence[ref] != sequence[query]:
                        raise ValueError(f"Chain {chain_id} mismatches official input sequence")
                    residue = residues[query]
                    identifier = f"{chain_id}{residue.id[1]}{residue.id[2].strip()}"
                    mapping[identifier] = target.start + ref
            if len(mapping) != len(sequence):
                raise ValueError(f"Chain {chain_id} contains residues outside the target sequence")
            report["mapping"].update(mapping)
        for hotspot in target.hotspots:
            if hotspot not in report["mapping"]:
                raise ValueError(f"Unmapped hotspot {hotspot}; use chain-prefixed input numbering")
        destination = folder / ("target" + source.suffix)
        if source != destination:
            shutil.copyfile(source, destination)
        report["structure"] = str(destination)
        report["structure_sha256"] = file_hash(destination)
    write_json(folder / "target.json", report)
    return report


def sequence_identity(first: str, second: str) -> float:
    aligner = PairwiseAligner(mode="global")
    aligner.match_score, aligner.mismatch_score = 2, -1
    aligner.open_gap_score, aligner.extend_gap_score = -2, -0.5
    alignment = aligner.align(first, second)[0]
    matches = sum(
        first[i] == second[j]
        for left, right in zip(*alignment.aligned, strict=True)
        for i, j in zip(range(*left), range(*right), strict=True)
    )
    return matches / max(len(first), len(second))


def annotate_sequence(candidate: Candidate):
    # These are sequence-only proxies, not exposed surface or expression predictions.
    candidate.metrics["sequence_hydrophobic_fraction"] = sum(
        aa in "AVILMFWY" for aa in candidate.sequence
    ) / len(candidate.sequence)
    candidate.metrics["sequence_cysteine_count"] = float(candidate.sequence.count("C"))
    for metric in ("sequence_hydrophobic_fraction", "sequence_cysteine_count"):
        candidate.metric_sources[metric] = "helixforge.sequence@1"


def basic_rejections(candidate: Candidate, spec: Campaign) -> list[str]:
    reasons = []
    if not spec.lengths[0] <= len(candidate.sequence) <= spec.lengths[1]:
        reasons.append("Sequence length outside campaign limits")
    hydrophobicity = sum(aa in "AVILMFWY" for aa in candidate.sequence) / len(candidate.sequence)
    limit = spec.policy.max_sequence_hydrophobic_fraction
    if limit is not None and hydrophobicity > limit:
        reasons.append("Sequence hydrophobic fraction exceeds limit")
    return reasons


def threshold_rejections(candidate: Candidate, thresholds: list[Threshold]) -> list[str]:
    reasons = []
    for threshold in thresholds:
        value = candidate.metrics.get(threshold.metric)
        source = candidate.metric_sources.get(threshold.metric)
        if value is None or (threshold.provider and source != threshold.provider):
            reasons.append(f"Missing required evidence: {threshold.metric}")
        elif (threshold.minimum is not None and value < threshold.minimum) or (
            threshold.maximum is not None and value > threshold.maximum
        ):
            reasons.append(f"Failed threshold: {threshold.metric}")
    return reasons


def assess(
    candidates: list[dict],
    spec: Campaign,
    screening_rejections: dict[str, list[str]] | None = None,
) -> tuple[list[dict], list[str]]:
    assessed = []
    for data in candidates:
        candidate = Candidate.model_validate(data).model_copy(deep=True)
        candidate.rejection_reasons = list((screening_rejections or {}).get(candidate.id, []))
        candidate.rejection_reasons += basic_rejections(candidate, spec)
        annotate_sequence(candidate)
        candidate.rejection_reasons += threshold_rejections(candidate, spec.policy.thresholds)
        if spec.policy.rank_metric:
            metric = spec.policy.rank_metric
            if metric not in candidate.metrics or (
                spec.policy.rank_provider
                and candidate.metric_sources.get(metric) != spec.policy.rank_provider
            ):
                candidate.rejection_reasons.append(f"Missing ranking evidence: {metric}")
        if spec.modality == "VHH" and (
            not candidate.cdr_sequence
            or candidate.metrics.get("vhh_format_valid") != 1
            or candidate.metric_sources.get("vhh_format_valid", "").partition("@")[0]
            not in spec.evaluators
        ):
            candidate.rejection_reasons.append("VHH numbering/CDR and format evidence required")
        candidate.rejection_reasons = list(dict.fromkeys(candidate.rejection_reasons))
        candidate.warnings = sorted(
            set(
                candidate.warnings
                + [
                    "Computational scores are not measured KD.",
                    "Expression, aggregation, glycan access and cell activity are not established.",
                ]
            )
        )
        assessed.append(candidate)
    eligible = [candidate for candidate in assessed if not candidate.rejection_reasons]
    if spec.policy.rank_metric:
        eligible.sort(
            key=lambda item: (
                (-1 if spec.policy.rank_higher else 1) * item.metrics[spec.policy.rank_metric],
                item.sequence,
                item.id,
            ),
        )
    else:
        eligible.sort(key=lambda item: (item.sequence, item.id))
    selected = []
    for candidate in eligible:
        sequence = candidate.cdr_sequence if spec.modality == "VHH" else candidate.sequence
        if any(
            sequence_identity(
                sequence,
                previous.cdr_sequence if spec.modality == "VHH" else previous.sequence,
            )
            >= spec.policy.max_identity
            for previous in selected
        ):
            candidate.rejection_reasons.append("Redundant with a higher-ranked selected candidate")
            continue
        if len(selected) < spec.policy.selection_limit:
            selected.append(candidate)
    return [candidate.model_dump(mode="json") for candidate in assessed], [
        candidate.id for candidate in selected
    ]
