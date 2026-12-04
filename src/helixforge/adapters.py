"""Local tool preparation and the explicit asynchronous AlphaFold HTTP contract."""

import csv
import math
import os
import re
import time
from pathlib import Path
from urllib.parse import quote

import httpx

from helixforge.files import file_hash, read_json, write_json
from helixforge.models import Candidate, Tool, ToolResult


class Cancelled(Exception):
    pass


class ToolFailure(Exception):
    def __init__(self, message, retryable=False, uncertain=False):
        super().__init__(message)
        self.retryable = retryable
        self.uncertain = uncertain


def prepare_local(tool: Tool, payload: dict, folder: Path) -> list[str]:
    input_path, output_path = folder / "input.json", folder / "result.json"
    write_json(input_path, payload)
    if tool.kind == "rfdiffusion":
        parameters = payload["parameters"]
        target = payload["campaign"]["target"]
        if not target.get("structure") or Path(target["structure"]).suffix.lower() != ".pdb":
            raise ToolFailure("RFdiffusion requires a PDB target input")
        contigs = parameters.get("contigs", "")
        if not isinstance(contigs, str) or not re.fullmatch(r"[A-Za-z0-9/ -]+", contigs):
            raise ToolFailure("Provide an explicit valid RFdiffusion contigs string")
        number = parameters.get("num_designs", 10)
        if not isinstance(number, int) or not 1 <= number <= 10000:
            raise ToolFailure("num_designs must be between 1 and 10000")
        output = folder / "backbones"
        output.mkdir(exist_ok=True)
        arguments = [
            f"inference.input_pdb={target['structure']}",
            f"inference.output_prefix={output / 'design'}",
            f"inference.num_designs={number}",
            f"inference.design_startnum={payload['seed']}",
            "inference.deterministic=True",
            f"contigmap.contigs=[{contigs}]",
        ]
        if target["hotspots"]:
            if not all(re.fullmatch(r"[A-Za-z][0-9]+", value) for value in target["hotspots"]):
                raise ToolFailure("RFdiffusion hotspots require chain-letter/residue-number format")
            arguments.append(f"ppi.hotspot_res=[{','.join(target['hotspots'])}]")
        return tool.argv + arguments
    if tool.kind == "bindcraft2":
        spec = payload["campaign"]
        params = dict(payload["parameters"])
        protected = {
            "targets",
            "target",
            "project_folder",
            "modality",
            "binder_lengths",
            "campaign_seed",
            "auto_multi_gpu",
            "gpu_ids",
            "workers_per_gpu",
            "max_workers_per_gpu",
            "number_of_final_designs",
            "resume",
        }
        if protected.intersection(params):
            raise ToolFailure(f"Protected BC2 parameters: {sorted(protected.intersection(params))}")
        if not spec["target"].get("structure"):
            raise ToolFailure("BindCraft2 requires a prepared target structure")
        target = spec["target"]
        campaign = params | {
            "targets": [
                {
                    "name": target["name"],
                    "target_path": target["structure"],
                    "chains": ",".join(target["chains"]),
                    "hotspots": ",".join(target["hotspots"]),
                }
            ],
            "modality": "binder" if spec["modality"] == "minibinder" else "VHH",
            "project_folder": str(folder / "bc2"),
            "campaign_seed": payload["seed"],
            "number_of_final_designs": spec["policy"]["selection_limit"],
            "max_trajectories": params.get("max_trajectories", 20),
            "auto_multi_gpu": False,
            "workers_per_gpu": 1,
            "max_workers_per_gpu": 1,
        }
        if spec["modality"] == "minibinder":
            campaign["binder_lengths"] = spec["lengths"]
        if not isinstance(campaign["max_trajectories"], int) or campaign["max_trajectories"] < 1:
            raise ToolFailure("max_trajectories must be a positive finite integer")
        campaign_path = folder / "bc2.json"
        write_json(campaign_path, campaign)
        return tool.argv + ["design", str(campaign_path)]
    replacements = {
        "{input}": str(input_path),
        "{output}": str(output_path),
        "{workdir}": str(folder),
    }
    return [_replace(argument, replacements) for argument in tool.argv]


def prepare_commands(tool: Tool, payload: dict, folder: Path) -> list[list[str]]:
    if tool.kind != "proteinmpnn":
        return [prepare_local(tool, payload, folder)]
    from Bio.PDB import PDBParser

    parameters = payload["parameters"]
    chain = parameters.get("binder_chain")
    if not isinstance(chain, str) or not re.fullmatch(r"[A-Za-z0-9]", chain):
        raise ToolFailure("ProteinMPNN requires an explicit single binder_chain")
    number = parameters.get("num_seq_per_target", 2)
    temperature = parameters.get("sampling_temp", 0.1)
    if not isinstance(number, int) or not 1 <= number <= 10000:
        raise ToolFailure("num_seq_per_target must be between 1 and 10000")
    if not isinstance(temperature, (int, float)) or not 0 < temperature <= 2:
        raise ToolFailure("sampling_temp must be in (0, 2]")
    manifest, commands = [], []
    for key, path in payload["artifacts"].items():
        if not key.startswith("backbone:"):
            continue
        pdb = Path(path).resolve()
        structure = PDBParser(QUIET=True).get_structure("backbone", pdb)
        if chain not in next(structure.get_models()):
            raise ToolFailure(f"Backbone {pdb.name} does not contain binder chain {chain}")
        output = folder / f"mpnn-{len(commands)}"
        commands.append(
            tool.argv
            + [
                "--pdb_path",
                str(pdb),
                "--pdb_path_chains",
                chain,
                "--out_folder",
                str(output),
                "--num_seq_per_target",
                str(number),
                "--sampling_temp",
                str(temperature),
                "--batch_size",
                "1",
                "--seed",
                str((payload["seed"] + len(commands)) or 1),
            ]
        )
        manifest.append(
            {
                "parent_id": key.removeprefix("backbone:"),
                "pdb": str(pdb),
                "fasta": str(output / "seqs" / (pdb.stem + ".fa")),
                "chain": chain,
            }
        )
    if not commands:
        raise ToolFailure("ProteinMPNN received no backbone artifacts")
    write_json(folder / "mpnn_manifest.json", manifest)
    return commands


def _replace(value: str, replacements: dict[str, str]) -> str:
    for key, replacement in replacements.items():
        value = value.replace(key, replacement)
    return value


def collect_local(tool: Tool, folder: Path) -> ToolResult:
    if tool.kind == "rfdiffusion":
        paths = sorted((folder / "backbones").glob("*.pdb"))
        if not paths:
            raise ToolFailure("RFdiffusion returned no PDB backbones")
        return ToolResult(
            artifacts={f"backbone:{folder.name}.{path.stem}": str(path) for path in paths}
        )
    if tool.kind == "proteinmpnn":
        from Bio import SeqIO

        candidates = []
        for item in read_json(folder / "mpnn_manifest.json"):
            records = list(SeqIO.parse(item["fasta"], "fasta"))
            if len(records) < 2:
                raise ToolFailure("ProteinMPNN returned no redesigned sequences")
            for record in records[1:]:
                sequence = str(record.seq)
                if "/" in sequence:
                    raise ToolFailure("Expected one designed ProteinMPNN chain")
                candidates.append(
                    Candidate(
                        id=f"mpnn-{len(candidates)}",
                        parent_id=item["parent_id"],
                        sequence=sequence,
                        structure=item["pdb"],
                        provenance={
                            "backbone_sha256": file_hash(Path(item["pdb"])),
                            "binder_chain": item["chain"],
                            "structure_kind": "unvalidated_backbone",
                            "mpnn_header": record.description,
                        },
                    )
                )
        return ToolResult(candidates=candidates)
    if tool.kind != "bindcraft2":
        return ToolResult.model_validate(read_json(folder / "result.json"))
    table = folder / "bc2" / "3_Ranked" / "!_Ranked.csv"
    candidates = []
    if table.exists():
        with table.open(newline="") as stream:
            for index, row in enumerate(csv.DictReader(stream)):
                sequence = row.get("Binder_Sequence")
                if not sequence:
                    raise ToolFailure("BC2 ranked table has no Binder_Sequence")
                metrics = {}
                for key, value in row.items():
                    if key == "Binder_Sequence":
                        continue
                    try:
                        number = float(value)
                        if math.isfinite(number):
                            metrics[key] = number
                    except (ValueError, TypeError):
                        continue
                design = row.get("design", "")
                exact = table.parent / f"{design}.cif"
                structures = (
                    [exact] if (design and Path(design).name == design and exact.is_file()) else []
                )
                candidates.append(
                    Candidate(
                        id=f"bc2-{index}",
                        sequence=sequence,
                        metrics=metrics,
                        structure=str(structures[0]) if structures else None,
                        provenance={
                            "bc2_row": row,
                            "bc2_structures": [str(path) for path in structures],
                        },
                    )
                )
    return ToolResult(
        candidates=candidates,
        artifacts={"campaign_folder": str(folder / "bc2")},
        notes=[] if candidates else ["BC2 produced no accepted ranked candidates"],
    )


def external_prediction(
    tool: Tool,
    payload: dict,
    folder: Path,
    job_id: str,
    deadline: float,
) -> ToolResult:
    reference = folder / "external.json"
    submission = folder / "submission.json"
    remote_may_exist = reference.exists() or submission.exists()
    if (folder / "cancel").exists() and not remote_may_exist:
        raise Cancelled("Cancelled before external submission")
    key = os.environ.get(tool.api_key_env, "") if tool.api_key_env else ""
    if tool.api_key_env and not key:
        raise ToolFailure(
            f"Missing credential environment variable {tool.api_key_env}",
            uncertain=remote_may_exist,
        )
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    headers["Idempotency-Key"] = job_id
    try:
        if submission.exists():
            saved_submission = read_json(submission)
            if (
                not isinstance(saved_submission, dict)
                or saved_submission.get("idempotency_key") != job_id
            ):
                raise ValueError("Persisted external idempotency key does not match the job")
        remote_id = read_json(reference)["job_id"] if reference.exists() else None
        if remote_id is not None and (not isinstance(remote_id, str) or not remote_id):
            raise ValueError("Invalid persisted remote job ID")
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ToolFailure("Cannot recover persisted remote job ID", uncertain=True) from error
    with httpx.Client(
        base_url=tool.base_url,
        headers=headers,
        timeout=tool.request_timeout_seconds,
        follow_redirects=False,
    ) as client:

        def request(method, path, **kwargs):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("External prediction execution timeout")
            response = client.request(
                method,
                path,
                timeout=min(tool.request_timeout_seconds, remaining),
                **kwargs,
            )
            response.raise_for_status()
            return response.json()

        try:
            if remote_id is None:
                write_json(submission, {"idempotency_key": job_id})
                response = request("POST", tool.submit_path, json=payload)
                remote_id = response["job_id"]
                if not isinstance(remote_id, str) or not remote_id:
                    raise ToolFailure("External job_id must be a non-empty string", uncertain=True)
                write_json(reference, {"job_id": remote_id})

            encoded = quote(remote_id, safe="")
            while True:
                if (folder / "cancel").exists():
                    raise Cancelled("Cancellation requested")
                status = request("GET", tool.status_path.format(job_id=encoded))["status"]
                if status == "succeeded":
                    return ToolResult.model_validate(
                        request("GET", tool.result_path.format(job_id=encoded))
                    )
                if status in ("failed", "cancelled"):
                    raise ToolFailure(f"External prediction {status}")
                if status not in ("queued", "running"):
                    raise ToolFailure(f"Unknown external job status: {status}", uncertain=True)
                time.sleep(min(tool.poll_seconds, max(0, deadline - time.monotonic())))
        except (Cancelled, TimeoutError):
            if remote_id:
                try:
                    client.post(
                        tool.cancel_path.format(job_id=quote(remote_id, safe="")),
                        timeout=tool.request_timeout_seconds,
                    ).raise_for_status()
                except httpx.HTTPError as error:
                    # Preserve the uncertainty: the remote job may still be consuming resources.
                    raise ToolFailure(
                        "Remote cancellation unconfirmed; operator review required",
                        uncertain=True,
                    ) from error
            raise
        except httpx.HTTPError as error:
            # Retrying is safe only when the server honors Idempotency-Key.
            retryable = isinstance(error, httpx.TransportError) or (
                isinstance(error, httpx.HTTPStatusError)
                and (error.response.status_code == 429 or error.response.status_code >= 500)
            )
            raise ToolFailure(
                type(error).__name__,
                retryable=retryable,
                uncertain=True,
            ) from error
        except (KeyError, ValueError, TypeError, OSError) as error:
            raise ToolFailure(
                f"Invalid external response: {type(error).__name__}",
                uncertain=True,
            ) from error
