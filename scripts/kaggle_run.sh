#!/usr/bin/env bash
# Run one of our scripts on a Kaggle GPU (T4 x2) with a hard time limit.
# usage: scripts/kaggle_run.sh <script.py> <slug> <max_seconds> [script arguments]
# GPUS=2 starts one process per GPU with torchrun. GPUS=0 runs without a GPU and uses no GPU hours.
# RUNS="seed=0;seed=1" instead starts one separate run per GPU, each with its own extra arguments.
# An entry that begins with a .py file runs that script with only its own arguments.
# INPUT=<slug> makes the output files of an earlier run available under /kaggle/input. Several: a,b
# DATA=<slug> does the same for your own Kaggle datasets.
# SAME=1 starts from the code of the last upload. A run that still waits in the queue needs that copy.
# Sign in once with: uvx kaggle auth login
set -euo pipefail
script=$1 slug=$2 limit=$3; shift 3
user=$(uvx kaggle config view | sed -n 's/.*username: *//p')
[ -n "$user" ] && [ "$user" != "None" ] || { echo "Not signed in to Kaggle"; exit 1; }

INPUT=${INPUT:-}
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT

# 1. Upload the code and the small real test sets as a private dataset.
if [ -n "${SAME:-}" ]; then
  marker=$(uvx kaggle datasets files "$user/khata-code" | grep -o '0_upload_[0-9]*\.txt' | head -1)
  [ -n "$marker" ] || { echo "No earlier upload found"; exit 1; }
else
  mkdir -p "$dir/code/data"
  cp -R khata configs scripts "$dir/code/"
  [ -d data/real ] && cp -R data/real "$dir/code/data/"
  find "$dir/code" -name __pycache__ -prune -exec rm -rf {} +
  echo "{\"id\": \"$user/khata-code\", \"title\": \"khata-code\", \"licenses\": [{\"name\": \"other\"}]}" \
    > "$dir/code/dataset-metadata.json"
  marker="0_upload_$(date +%s).txt"  # the 0 puts it first in the file list
  echo "$slug" > "$dir/code/$marker"
  if uvx kaggle datasets status "$user/khata-code" >/dev/null 2>&1; then
    uvx kaggle datasets version -p "$dir/code" -m "$slug" -r zip -q
  else
    uvx kaggle datasets create -p "$dir/code" -r zip -q
  fi
  # Kaggle needs a while to unpack an upload, and until then a run would quietly get the old code.
  for _ in $(seq 40); do
    files=$(uvx kaggle datasets files "$user/khata-code" 2>/dev/null || true)
    [[ $files == *"$marker"* ]] && break
    sleep 6
  done
  [[ $files == *"$marker"* ]] || { echo "The new code did not arrive on Kaggle, nothing was started"; exit 1; }
fi

# 2. Start a private run that executes the script from that dataset.
cat > "$dir/main.py" <<PY
import glob, os, runpy, shutil, subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "num2words"], check=True)
assert glob.glob("/kaggle/input/**/$marker", recursive=True), "this run got an old copy of the code"
found = glob.glob("/kaggle/input/**/khata/config.py", recursive=True)
root = os.path.dirname(os.path.dirname(found[0]))
shutil.copytree(root, "/tmp/khata", dirs_exist_ok=True)
sys.path.insert(0, "/tmp/khata")
os.environ["PYTHONPATH"] = "/tmp/khata"
os.environ["KHATA_ROOT"] = "/tmp/khata"
os.environ["KHATA_RAW"] = "/tmp/raw"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.argv = "$script $*".split()
runs = "${RUNS:-}".split(";")
if runs != [""]:
    commands = [r.split() if r.split()[0].endswith(".py") else sys.argv + r.split() for r in runs]
    procs = [subprocess.Popen([sys.executable, "/tmp/khata/" + command[0], *command[1:]],
                              env={**os.environ, "CUDA_VISIBLE_DEVICES": str(i)})
             for i, command in enumerate(commands)]
    # Wait for all of them, so one crash does not stop the other run.
    if any([p.wait() for p in procs]):
        sys.exit(1)
elif ${GPUS:-1} > 1:
    subprocess.run(["torchrun", "--standalone", "--nproc_per_node", "${GPUS:-1}",
                    "/tmp/khata/$script", *sys.argv[1:]], check=True)
else:
    runpy.run_path("/tmp/khata/$script", run_name="__main__")
PY
earlier=""
for name in ${INPUT//,/ }; do earlier="$earlier${earlier:+, }\"$user/$name\""; done
data="\"$user/khata-code\""
DATA=${DATA:-}
for name in ${DATA//,/ }; do data="$data, \"$user/$name\""; done
cat > "$dir/kernel-metadata.json" <<JSON
{"id": "$user/$slug", "title": "$slug", "code_file": "main.py", "language": "python",
 "kernel_type": "script", "is_private": true, "enable_gpu": $([ "${GPUS:-1}" = 0 ] && echo false || echo true), "enable_internet": true,
 "dataset_sources": [$data], "kernel_sources": [$earlier]}
JSON
accelerator=(--accelerator NvidiaTeslaT4)
[ "${GPUS:-1}" != 0 ] || accelerator=()
uvx kaggle kernels push -p "$dir" ${accelerator[@]+"${accelerator[@]}"} --timeout "$limit"
echo "status: uvx kaggle kernels status $user/$slug"
echo "output: uvx kaggle kernels output $user/$slug -p outputs/$slug"
