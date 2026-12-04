import json
import subprocess
from pathlib import Path, PurePosixPath


ROOT = Path(__file__).resolve().parents[2]
TOOLS = {
    "external/BindCraft2": (
        "https://github.com/PacesaLab/BindCraft2.git",
        "bindcraft.py",
    ),
    "external/RFdiffusion": (
        "https://github.com/RosettaCommons/RFdiffusion.git",
        "scripts/run_inference.py",
    ),
    "external/ProteinMPNN": (
        "https://github.com/dauparas/ProteinMPNN.git",
        "protein_mpnn_run.py",
    ),
}


def test_vendored_tool_submodules_are_pinned():
    submodules = (ROOT / ".gitmodules").read_text(encoding="utf-8")
    for path, (url, entrypoint) in TOOLS.items():
        entry = subprocess.run(
            [
                "git",
                "-c",
                f"safe.directory={ROOT.as_posix()}",
                "ls-files",
                "--stage",
                path,
            ],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        gitlink = entry.stdout.strip()
        assert gitlink.startswith("160000 "), gitlink
        assert f'path = {path}' in submodules
        assert f'url = {url}' in submodules
        if (ROOT / path).is_dir():
            assert (ROOT / path / entrypoint).is_file()


def test_server_settings_point_at_the_vendored_tool_repositories():
    settings = json.loads(
        (ROOT / "examples" / "workflow" / "settings.server.json").read_text(encoding="utf-8")
    )
    expected = {
        "bindcraft2": "/srv/HelixForge/external/BindCraft2",
        "rfdiffusion": "/srv/HelixForge/external/RFdiffusion",
        "proteinmpnn": "/srv/HelixForge/external/ProteinMPNN",
    }
    for tool, expected_path in expected.items():
        assert PurePosixPath(settings["tools"][tool]["cwd"]) == PurePosixPath(expected_path)
