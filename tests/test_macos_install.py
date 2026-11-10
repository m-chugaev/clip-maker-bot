import os
import stat
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / "scripts" / "macos" / "lib.sh"

FFMPEG = r"""#!/bin/bash
mode=""
for arg in "$@"; do
  case "$arg" in
    -filters) mode=filters ;;
    -encoders) mode=encoders ;;
  esac
done
if [[ "$mode" == "filters" ]]; then
  printf '%s\n' "TSC chromakey" "TSC despill" " .. ass"
  python3 -c 'import sys; sys.stdout.write("filler\n"*200000)'
elif [[ "$mode" == "encoders" ]]; then
  printf '%s\n' "V..... libx264"
  python3 -c 'import sys; sys.stdout.write("filler\n"*200000)'
else
  exit 1
fi
"""

UV = r"""#!/bin/bash
printf '%s\n' "$*" >> "$UV_LOG"
if [[ "$1" == "venv" ]]; then
  if [[ -x .venv/bin/python ]]; then
    case " $* " in
      *" --allow-existing "*|*" --clear "*) ;;
      *)
        echo "already exists" >&2
        exit 2
        ;;
    esac
  fi
  mkdir -p .venv/bin
  printf '%s\n' '#!/bin/sh' 'exit 0' > .venv/bin/python
  chmod +x .venv/bin/python
  exit 0
fi
if [[ "$1" == "pip" ]]; then
  exit 0
fi
echo "unexpected: $*" >&2
exit 1
"""


def _write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def test_ffmpeg_ok_ignores_sigpipe(tmp_path: Path) -> None:
    binary = tmp_path / "ffmpeg"
    _write(binary, FFMPEG)
    script = f"""
set -euo pipefail
source "{LIB}"
set +e
"{binary}" -hide_banner -filters 2>/dev/null | grep -w -q chromakey
pipe_rc=$?
set -e
if [[ "$pipe_rc" -eq 0 ]]; then
  echo "fixture did not trip pipefail" >&2
  exit 1
fi
clipmaker_ffmpeg_ok "{binary}"
broken="{tmp_path / "missing"}"
if clipmaker_ffmpeg_ok "$broken"; then
  echo "missing binary accepted" >&2
  exit 1
fi
"""
    completed = subprocess.run(
        ["bash", "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr


def test_venv_rerun_keeps_existing(tmp_path: Path) -> None:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    _write(bindir / "uv", UV)
    log = tmp_path / "uv.log"
    project = tmp_path / "project"
    project.mkdir()
    env = os.environ.copy()
    env["PATH"] = f"{bindir}{os.pathsep}{env.get('PATH', '')}"
    env["UV_LOG"] = str(log)
    script = f"""
set -euo pipefail
source "{LIB}"
clipmaker_venv "{project}"
clipmaker_venv "{project}"
"""
    completed = subprocess.run(
        ["bash", "-c", script],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert completed.returncode == 0, completed.stderr
    lines = log.read_text(encoding="utf-8").splitlines()
    venv_lines = [line for line in lines if line.startswith("venv ")]
    assert len(venv_lines) == 2
    assert all("--allow-existing" in line for line in venv_lines)
    assert all("--managed-python" in line for line in venv_lines)
    assert all("--python 3.12" in line for line in venv_lines)
    assert (project / ".venv" / "bin" / "python").is_file()


def test_link_ffmpeg_into_venv(tmp_path: Path) -> None:
    root = tmp_path / "proj"
    src = root / "assets" / "bin" / "ffmpeg"
    src.parent.mkdir(parents=True)
    _write(src, "#!/bin/sh\nexit 0\n")
    script = f"""
set -euo pipefail
source "{LIB}"
clipmaker_link_ffmpeg "{root}"
clipmaker_link_ffmpeg "{root}"
"""
    completed = subprocess.run(["bash", "-c", script], check=False, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    dest = root / ".venv" / "bin" / "ffmpeg"
    assert dest.is_symlink()
    assert dest.resolve() == src.resolve()
    missing = tmp_path / "empty"
    missing.mkdir()
    quiet = subprocess.run(
        ["bash", "-c", f'set -euo pipefail; source "{LIB}"; clipmaker_link_ffmpeg "{missing}"'],
        check=False,
        capture_output=True,
        text=True,
    )
    assert quiet.returncode == 0, quiet.stderr
    assert not (missing / ".venv" / "bin" / "ffmpeg").exists()


def test_face_model_keeps_existing_file(tmp_path: Path) -> None:
    root = tmp_path / "proj"
    dest = root / "assets" / "models" / "face_detection_yunet_2023mar.onnx"
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"already")
    script = f"""
set -euo pipefail
source "{LIB}"
clipmaker_face_model "{root}"
"""
    completed = subprocess.run(["bash", "-c", script], check=False, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    assert dest.read_bytes() == b"already"
