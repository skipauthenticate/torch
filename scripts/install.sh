#!/usr/bin/env bash
# Installs the engine, the server and the model files on a Jetson AGX Orin (docs/install.md): checks the system,
# builds into a prefix, makes the server's virtual environment, downloads or verifies the model's shards, builds
# the draft-layer file on this machine and runs a smoke test. Never uses sudo. Safe to run again: each step keeps what
# is already done (a download resumes). Prints every path it writes.
set -euo pipefail

SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
BASE_REPO=Qwen/Qwen3.8-Flash-Next
BASE_REVISION=de4b8e4d43b917e7706784d8bb445c9af86a3540
# The smoke test: a one-question chat prompt (thinking off) and its 16 greedy tokens per model, recorded on the Orin.
SMOKE_PROMPT=248045,846,198,3710,369,279,6511,314,9338,30,21134,303,799,11316,13,248046,198,248045,74455,198,248068,271,248069,271

usage() {
    cat <<'EOF'
usage: scripts/install.sh [options]

  --quant NAME             the model file: IQ3_S or UD-IQ3_XXS (Qwen3.8-Flash-Next), Qwen4-UD-Q6_K_XL or
                           Qwen4-IQ3_XXS (Qwen4-35B-A3B), or Glimmer-Q8_0 or Glimmer-UD-Q4_K_XL (Muse Glimmer 1.5
                           30B) (docs/model-files.md); default: the one installed last (PREFIX/share/torch/quant),
                           else IQ3_S
  --accept-model-licenses  accept the model repositories' licenses (printed first) without a prompt
  --prefix DIR             where to install (default ~/.local): bin/, lib/, include/ and share/torch/
  --models DIR             where the model's shards are or go (default PREFIX/share/torch/models); shards
                           already there are verified in place, missing ones downloaded, partial ones resumed
  --steps LIST             some of build,server,models,draft,smoke (default all, in that order)
  --jobs N                 parallel compile jobs (default 4)
  --wrap CMD               run the build and the smoke test through CMD (a shared machine's GPU lock)
  --check                  only check the system; change nothing
  --no-gpu-check           skip the Jetson, JetPack, CUDA and memory checks (CI)

HF_TOKEN, when set, is sent to Hugging Face as a bearer token (never printed). HF_ENDPOINT, when set, replaces
https://huggingface.co for the model's shards (a mirror).
EOF
}

PREFIX="$HOME/.local" MODELS="" ACCEPT=0 CHECK_ONLY=0 GPU_CHECK=1 JOBS=4 STEPS="build,server,models,draft,smoke" WRAP=""
QUANT=""
while [ $# -gt 0 ]; do
    case "$1" in
        --quant) QUANT=$2; shift ;;
        --accept-model-licenses) ACCEPT=1 ;;
        --prefix) PREFIX=$2; shift ;;
        --models) MODELS=$2; shift ;;
        --steps) STEPS=$2; shift ;;
        --jobs) JOBS=$2; shift ;;
        --wrap) WRAP=$2; shift ;;
        --check) CHECK_ONLY=1 ;;
        --no-gpu-check) GPU_CHECK=0 ;;
        -h | --help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
    shift
done
# Without --quant, the model file installed last (recorded in SHARE/quant once the licenses are accepted).
SHARE="$PREFIX/share/torch"
REMEMBERED=$(cat "$SHARE/quant" 2>/dev/null || true)
QUANT_FROM=--quant
if [ -z "$QUANT" ]; then
    QUANT=${REMEMBERED:-IQ3_S}
    QUANT_FROM=$([ -n "$REMEMBERED" ] && echo "$SHARE/quant" || echo "the default")
fi
FOLDER=$QUANT BUILD_DRAFT=1  # the shards' folder in the repository; a Qwen3.8 file's draft layer is built here
VISION=""                    # the vision encoder, at the repository's root: images in prompts (Qwen4)
NGRAM=""                     # the repository's n-gram table file that is shard 2 (Qwen4 GSQ-RCO)
DRAFT_FILE=""                # a draft-layer file in the repository's DRAFT_DIR/ folder, at DRAFT_REVISION
DRAFT_DIR=MTP                # (Qwen4's multi-token-prediction block in MTP/, Muse Glimmer's block drafter in dflash/)
DRAFT_REPO=""                # the repository of that file when it is not the model's
case "$QUANT" in
    IQ3_S)
        GGUF_REPO=ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF GGUF_LICENSE=Apache-2.0
        GGUF_REVISION=ed59f92082b1e93c0e96d60a8b11aab089b52f09
        SHARDS=(Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-0000{1,2}-of-00002.gguf)
        SMOKE_IDS=760,6511,314,9338,369,11751,13,248046,198,248044,248045,846,198,248046,198,248045 ;;
    UD-IQ3_XXS)
        GGUF_REPO=unsloth/Qwen3.8-Flash-Next-GGUF GGUF_LICENSE='"other" on its model card'
        GGUF_REVISION=f5d175de2cf7f720d45d6064019a81fcf056e986
        SHARDS=(Qwen3.8-Flash-Next-UD-IQ3_XXS-0000{1,2,3,4}-of-00004.gguf)
        SMOKE_IDS=760,6511,314,9338,369,11751,13,248046,198,248044,248045,846,198,248046,198,248045 ;;
    Qwen4-UD-Q6_K_XL)  # the draft layer is Qwen's updated multi-token-prediction block of December 7, a file of its own
        GGUF_REPO=unsloth/Qwen4-35B-A3B-GGUF GGUF_LICENSE=Apache-2.0 FOLDER=UD-Q6_K_XL BUILD_DRAFT=0
        VISION=mmproj-BF16.gguf
        GGUF_REVISION=85a51187d937d87d799be9a10fa30732ee31432c
        DRAFT_FILE=mtp-Qwen4-35B-A3B-Q8_0.gguf DRAFT_REVISION=400b9113d44de8dfb8541a690aebbeaf8f597d3b
        SHARDS=(Qwen4-35B-A3B-UD-Q6_K_XL-0000{1,2}-of-00002.gguf)
        SMOKE_PROMPT=248045,8678,198,24342,286,4879,369,716,310,974,13,248046,198,248045,846,198,3710,369,279,6511,314,9338,30,21134,303,799,11316,13,248046,198,248045,74455,198,248068,248069
        SMOKE_IDS=760,6511,314,9338,369,11751,13,248046,198,248044,2,220,16,15,7891,88
        # the image smoke test: tests/model/images/chart.ppm.gz with "Which day sold the most apples, and how many?"
        SMOKE_IMAGE_PROMPT=248045,8678,198,24342,286,4879,369,716,310,974,13,248046,198,248045,846,198,248053,248056,248054,22365,1834,5898,279,1379,39332,11,321,1204,1599,30,248046,198,248045,74455,198,248068,248069
        SMOKE_IMAGE_IDS=27775,383,279,3498,9207,3766,25,271,12,561,18016,3498,364,2972,10772,332 ;;
    Qwen4-IQ3_XXS)  # GSQ-RCO: shard 2 is the repository's n-gram table at Q8_0, UD-Q6_K_XL's shard 2 byte for byte;
        # the draft layer is UD-Q6_K_XL's file, faster than the Q4_K copy of the same block in shard 1
        GGUF_REPO=ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF GGUF_LICENSE=Apache-2.0 FOLDER="" BUILD_DRAFT=0
        VISION=mmproj-Qwen4-35B-A3B-BF16.gguf NGRAM=ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf
        GGUF_REVISION=38e9fe264223145a2c0b52e77d569da0a1161e9f
        DRAFT_FILE=mtp-Qwen4-35B-A3B-Q8_0.gguf DRAFT_REPO=unsloth/Qwen4-35B-A3B-GGUF
        DRAFT_REVISION=400b9113d44de8dfb8541a690aebbeaf8f597d3b
        SHARDS=(Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-0000{1,2}-of-00002.gguf)
        SMOKE_PROMPT=248045,8678,198,24342,286,4879,369,716,310,974,13,248046,198,248045,846,198,3710,369,279,6511,314,9338,30,21134,303,799,11316,13,248046,198,248045,74455,198,248068,248069
        SMOKE_IDS=760,6511,314,9338,369,11751,13,248046,198,248044,248044,27,596,523,420,1787
        SMOKE_IMAGE_PROMPT=248045,8678,198,24342,286,4879,369,716,310,974,13,248046,198,248045,846,198,248053,248056,248054,22365,1834,5898,279,1379,39332,11,321,1204,1599,30,248046,198,248045,74455,198,248068,248069
        SMOKE_IMAGE_IDS=27775,383,279,3498,9207,11,2972,38867,332,5898,279,1379,39332,11,440,264 ;;
    Glimmer-Q8_0 | Glimmer-UD-Q4_K_XL)  # text only; the DFlash-2 block drafter is a file of its own in dflash/
        GGUF_REPO=unsloth/Muse-Glimmer-1.5-30B-GGUF GGUF_LICENSE=Apache-2.0 FOLDER="" BUILD_DRAFT=0
        GGUF_REVISION=3fd47b689ebdc2e160b537717cae869a85e1811a
        DRAFT_FILE=dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf DRAFT_DIR=dflash DRAFT_REVISION=$GGUF_REVISION
        SHARDS=("Muse-Glimmer-1.5-30B-${QUANT#Glimmer-}.gguf")
        # "What is the capital of France? Answer in one word." in its chat template, reasoning effort low; both files
        # begin the same reasoning: " to=self<|message|>What is capital of France? Answer in one word.\n\nWe need"
        SMOKE_PROMPT=200000,200022,15651,200023,4662,583,315,3224,4263,4625,7475,1565,29328,618,24227,101712,17553,71234,368,111198,67059,38,220,837,34,25,2974,25,1675,1574,8048,4282,38,220,837,34,25,738,25,451,1574,34956,300,9762,38,220,36,1574,7533,290,10116,41712,393,1789,3623,4568,25,392,2540,1217,1566,35538,341,7935,14479,335,25,392,13929,811,1217,1941,130639,26001,18870,2467,290,43910,917,6639,6050,24,4414,12485,4298,328,290,1941,3020,537,1867,7935,13915,335,25,392,1556,1217,12485,511,1352,290,43910,4651,24,2203,486,262,13544,3495,537,113026,4097,511,110118,393,290,46103,22383,39,641,702,1161,393,853,55985,18870,537,10453,20276,1574,15,14757,73965,38,392,2540,706,392,13929,811,706,392,1556,4205,200008,200022,1556,200023,3668,373,290,7963,323,11698,43,10505,310,1085,2918,26,200008,200022,140680
        SMOKE_IDS=328,19669,200023,3668,373,7963,323,11698,43,10505,310,1085,2918,1574,2991,1657 ;;
    *)
        echo "install.sh: --quant takes IQ3_S, UD-IQ3_XXS, Qwen4-UD-Q6_K_XL, Qwen4-IQ3_XXS, Glimmer-Q8_0 or" \
            "Glimmer-UD-Q4_K_XL, not $QUANT (from $QUANT_FROM)." >&2
        exit 2 ;;
esac
SHARD1=${SHARDS[0]}
mkdir_p() { [ -d "$1" ] || { mkdir -p "$1"; echo "wrote $1/"; }; }
die() { echo "install.sh: $*" >&2; exit 1; }
step() { case ",$STEPS," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }
wrapped() {
    if [ -n "$WRAP" ]; then
        local -a w
        read -ra w <<<"$WRAP"
        "${w[@]}" "$@"
    else
        "$@"
    fi
}
sha_of() { awk -v f="$1" '$2 == f { print $1 }' "$SRC/scripts/models.sha256"; }
free_bytes() { df -P -B1 "$1" | awk 'NR == 2 { print $4 }'; }
need_space() {  # need_space DIR BYTES WHAT
    local free
    free=$(free_bytes "$1")
    [ "$free" -ge "$2" ] || die "$3 needs $(($2 / 1000000000)) GB free in $1, which has $((free / 1000000000)) GB."
}

# ---- checks ---------------------------------------------------------------------------------------------------------
NVCC="${CUDACXX:-}"
[ -n "$NVCC" ] || NVCC=$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)
# JetPack 6 is community-tested (docs/install.md). Its Ubuntu 22.04 has CMake 3.22 and Python 3.10, older than the
# build and the server need, so there the installer fetches these pinned builds into SHARE/tools.
CMAKE=cmake PYTHON=python3 FETCH=() TOOLS=0
[ "$(uname -m)" = aarch64 ] && grep -qx 'VERSION_ID="22.04"' /etc/os-release 2>/dev/null && TOOLS=1
CMAKE_VERSION=3.31.12 CMAKE_SHA256=83f8fd91d2038a56556e1400390fcfe42f79602940c494f6c6f1cdae7f9e7f40
CMAKE_URL=https://github.com/Kitware/CMake/releases/download/v$CMAKE_VERSION/cmake-$CMAKE_VERSION-linux-aarch64.tar.gz
PYTHON_VERSION=3.12.16 PYTHON_SHA256=f6ef16a71467610f47734e0621aaf4e7d3ea14e8000ca62999e43a02e25065a0
PYTHON_URL=https://github.com/astral-sh/python-build-standalone/releases/download/20261211/cpython-$PYTHON_VERSION%2B20261211-aarch64-unknown-linux-gnu-install_only_stripped.tar.gz
check_system() {
    local failed=0 apt=() version
    ok() { printf '  ok       %s\n' "$1"; }
    missing() { printf '  MISSING  %s\n' "$1"; failed=1; [ -z "${2:-}" ] || apt+=("$2"); }
    pinned() {  # pinned WHAT NAME FOUND: the build in SHARE/tools/NAME, fetched after the licenses if it is not there
        if [ -d "$SHARE/tools/$2" ]; then
            ok "$1 ($SHARE/tools/$2)"
        else
            printf '  fetch    %s into %s (found %s)\n' "$1" "$SHARE/tools/$2" "$3"
            FETCH+=("$2")
        fi
    }
    echo "checking the system"
    if [ "$GPU_CHECK" = 1 ]; then
        version=$(dpkg-query -W -f='${Version}' nvidia-jetpack 2>/dev/null || true)
        case "$version" in
            7.*) ok "JetPack $version" ;;
            6.*) ok "JetPack $version, community-tested: Torch is tested on JetPack 7 (docs/install.md)" ;;
            *) missing "JetPack 7, or 6 community-tested (nvidia-jetpack: ${version:-not installed})" ;;
        esac
        if tr '\0' ' ' </proc/device-tree/compatible 2>/dev/null | grep -q 'nvidia,tegra234'; then
            ok "Jetson AGX Orin (tegra234, sm_87)"
        else
            missing "a Jetson AGX Orin (tegra234, sm_87)"
        fi
        version=$("$NVCC" --version 2>/dev/null | sed -n 's/.*release \([0-9.]*\).*/\1/p' || true)
        case "$version" in
            13.* | 12.[6-9]) ok "CUDA $version ($NVCC)" ;;
            *) missing "CUDA 13.x nvcc, or 12.6 or newer on JetPack 6 (set CUDACXX; found: ${version:-none})" ;;
        esac
        version=$(awk '/MemTotal/ { printf "%d", $2 / 1048576 }' /proc/meminfo)
        if [ "$version" -ge 60 ]; then ok "memory ${version} GiB"; else missing "64 GB of memory (found ${version} GiB)"; fi
    fi
    version=$(cmake --version 2>/dev/null | sed -n 's/cmake version \([0-9.]*\).*/\1/p' || true)
    if [ -n "$version" ] && printf '3.24\n%s\n' "$version" | sort -C -V; then
        ok "cmake $version"
    elif [ "$TOOLS" = 1 ]; then
        CMAKE=$SHARE/tools/cmake/bin/cmake
        pinned "cmake $CMAKE_VERSION" cmake "${version:-none}"
    else
        missing "cmake >= 3.24 (found ${version:-none})" cmake
    fi
    if command -v ninja >/dev/null; then ok "ninja $(ninja --version)"; else missing "ninja" ninja-build; fi
    if printf '#include <span>\nint main() { std::span<int> s; return static_cast<int>(s.size()); }\n' |
        "${CXX:-c++}" -std=c++20 -x c++ - -o /dev/null 2>/dev/null; then
        ok "C++20 compiler (${CXX:-c++})"
    else
        missing "a C++20 compiler" g++
    fi
    version=$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null || true)
    if [ "$version" = 3.12 ] && python3 -c 'import venv, ensurepip' 2>/dev/null; then
        ok "python 3.12 with venv"
    elif [ "$TOOLS" = 1 ]; then
        PYTHON=$SHARE/tools/python/bin/python3
        pinned "python $PYTHON_VERSION" python "${version:-none}"
    else
        missing "python 3.12 with venv (found ${version:-none})" python3-venv
    fi
    for tool in curl sha256sum; do
        if command -v "$tool" >/dev/null; then ok "$tool"; else missing "$tool" "$([ "$tool" = curl ] && echo curl || echo coreutils)"; fi
    done
    if [ ${#apt[@]} -gt 0 ]; then
        echo "install the missing packages with: sudo apt-get install -y ${apt[*]}"
    fi
    return $failed
}

if [ "$CHECK_ONLY" = 1 ]; then
    check_system
    exit
fi
check_system || die "fix the checks above and run again."

# ---- licenses -------------------------------------------------------------------------------------------------------
if [ "$BUILD_DRAFT" = 1 ]; then
    cat <<EOF

This project's code is MIT. The model files are not part of it: the installer downloads them, and builds the draft
layer from another model, under the repositories' own licenses:
  $GGUF_REPO (revision ${GGUF_REVISION:0:8}, $QUANT): $GGUF_LICENSE
    https://huggingface.co/$GGUF_REPO
  $BASE_REPO (revision ${BASE_REVISION:0:8}): "other" on its model card (qwen-community-1.0); the
    quantized model is derived from it, and the draft layer is built from it on this machine
    https://huggingface.co/$BASE_REPO/blob/$BASE_REVISION/LICENSE

EOF
else
    cat <<EOF

This project's code is MIT. The model file is not part of it: the installer downloads it under its repository's
license:
  $GGUF_REPO (revision ${GGUF_REVISION:0:8}${FOLDER:+, $FOLDER}): $GGUF_LICENSE, as the model it is quantized from
    https://huggingface.co/$GGUF_REPO
EOF
    [ -z "$DRAFT_REPO" ] || cat <<EOF
  $DRAFT_REPO (revision ${DRAFT_REVISION:0:8}, MTP/$DRAFT_FILE): Apache-2.0, the draft layer
    https://huggingface.co/$DRAFT_REPO
EOF
    echo
fi
if [ "$ACCEPT" != 1 ]; then
    if [ -t 0 ]; then
        read -r -p "Type yes to accept the licenses: " answer
        [ "$answer" = yes ] || die "the licenses were not accepted; nothing was downloaded."
    else
        die "read the licenses above and pass --accept-model-licenses to accept them."
    fi
fi

MODELS="${MODELS:-$SHARE/models}"
DRAFT="$SHARE/draft/draft-iq4.gguf"
[ "$BUILD_DRAFT" = 1 ] || DRAFT="$MODELS/${DRAFT_FILE:-$SHARD1}"
mkdir_p "$SHARE"
echo "model file: $QUANT (from $QUANT_FROM)"
if [ "$REMEMBERED" != "$QUANT" ]; then  # a later run without --quant keeps this model file
    echo "$QUANT" >"$SHARE/quant"
    echo "wrote $SHARE/quant"
fi
# The server launcher for this model file: written by the server step, and again whenever the models step runs.
write_launcher() {
    mkdir_p "$PREFIX/bin"
    local vision=""
    [ -z "$VISION" ] || vision=" --vision \"$MODELS/$VISION\""
    cat >"$PREFIX/bin/torch-server" <<EOF
#!/bin/sh
# torch_server with the files scripts/install.sh installed (docs/server.md); more options after these are passed on.
PYTHONPATH="$SHARE/server" exec "$SHARE/venv/bin/python" -m torch_server --library "$PREFIX/lib/libtorch_engine.so" \\
  --torch-bin "$PREFIX/bin/torch" --model "$MODELS/$SHARD1" --draft "$DRAFT"$vision "\$@"
EOF
    chmod 755 "$PREFIX/bin/torch-server"
    echo "wrote $PREFIX/bin/torch-server ($SHARD1)"
}

# ---- tools ----------------------------------------------------------------------------------------------------------
# JetPack 6: the pinned CMake and Python the checks listed, each checked against its sha256 before it is unpacked.
fetch() {  # fetch NAME: SHARE/tools/NAME from its pinned build
    local url sha tgz="$SHARE/tools/$1.tar.gz"
    case "$1" in cmake) url=$CMAKE_URL sha=$CMAKE_SHA256 ;; *) url=$PYTHON_URL sha=$PYTHON_SHA256 ;; esac
    rm -rf "$SHARE/tools/$1.part"
    mkdir -p "$SHARE/tools/$1.part"
    echo "downloading $url"
    curl --fail --location --retry 5 --retry-delay 10 --silent --show-error --output "$tgz" "$url"
    [ "$(sha256sum "$tgz" | cut -d' ' -f1)" = "$sha" ] || die "$url does not have the sha256 in this script."
    tar -xzf "$tgz" -C "$SHARE/tools/$1.part" --strip-components 1
    rm "$tgz"
    mv "$SHARE/tools/$1.part" "$SHARE/tools/$1"
    echo "wrote $SHARE/tools/$1/"
}
for name in "${FETCH[@]}"; do fetch "$name"; done

# ---- build ----------------------------------------------------------------------------------------------------------
if step build; then
    echo "building into $SHARE/build"
    # A build folder configured from another clone makes CMake stop ("does not match the source"). The folder holds
    # only this installer's build cache, so it starts again.
    cache_src=$(sed -n 's/^CMAKE_HOME_DIRECTORY:INTERNAL=//p' "$SHARE/build/CMakeCache.txt" 2>/dev/null || true)
    if [ -n "$cache_src" ] && [ "$(cd "$cache_src" 2>/dev/null && pwd -P)" != "$(cd "$SRC" && pwd -P)" ]; then
        rm -rf "${SHARE:?}/build"
        echo "removed $SHARE/build: it was configured from $cache_src"
    fi
    nice -n 10 "$CMAKE" -S "$SRC" -B "$SHARE/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="$NVCC" >/dev/null
    wrapped nice -n 10 "$CMAKE" --build "$SHARE/build" --target torch torch_engine_shared -j "$JOBS"
    for f in "bin/torch:$SHARE/build/torch:755" "lib/libtorch_engine.so:$SHARE/build/libtorch_engine.so:644" \
        "include/torch_engine.h:$SRC/include/torch_engine.h:644"; do
        IFS=: read -r to from mode <<<"$f"
        install -D -m "$mode" "$from" "$PREFIX/$to"
        echo "wrote $PREFIX/$to"
    done
fi

# ---- server ---------------------------------------------------------------------------------------------------------
if step server; then
    if [ ! -x "$SHARE/venv/bin/python" ]; then
        "$PYTHON" -m venv "$SHARE/venv"
        echo "wrote $SHARE/venv/"
    fi
    "$SHARE/venv/bin/pip" install --quiet --disable-pip-version-check --no-deps --require-hashes -r "$SRC/server/requirements.txt"
    rm -rf "$SHARE/server"
    mkdir -p "$SHARE/server"
    cp -R "$SRC/server/torch_server" "$SHARE/server/"
    find "$SHARE/server" -name __pycache__ -prune -exec rm -rf {} +
    echo "wrote $SHARE/server/torch_server/"
    rm -rf "$SHARE/calibration"  # the placement and draft vocabulary the server uses by default
    cp -R "$SRC/calibration" "$SHARE/calibration"
    echo "wrote $SHARE/calibration/"
    write_launcher
fi

# ---- models ---------------------------------------------------------------------------------------------------------
# A file is hashed once: the stamp records its sha256, size and time, and a later run skips a file that still matches.
verified() {  # verified PATH NAME: true when PATH has NAME's sha256 (hashing it unless its stamp still matches)
    local want got stamp="$SHARE/verified/$2" now
    want=$(sha_of "$2")
    now="$want $(stat -L -c '%s %Y' "$1")"
    [ -f "$stamp" ] && [ "$(cat "$stamp")" = "$now" ] && return 0
    echo "verifying $1"
    got=$(sha256sum "$1" | cut -d' ' -f1)
    [ "$got" = "$want" ] || { echo "  sha256 $got, expected $want" >&2; return 1; }
    mkdir -p "$SHARE/verified"
    echo "$now" >"$stamp"
    echo "wrote $stamp"
}
curl_auth() {  # the token reaches curl through a file descriptor, never the command line
    if [ -n "${HF_TOKEN:-}" ]; then
        curl --config <(printf 'header = "Authorization: Bearer %s"\n' "$HF_TOKEN") "$@"
    else
        curl "$@"
    fi
}
# a shard is in the quant's folder, the vision encoder at the repository's root, an n-gram table shard under its
# repository name, a draft file in DRAFT_DIR/ of its repository at its revision
shard_url() {
    local at="${FOLDER:+$FOLDER/}$1" revision=$GGUF_REVISION repo=$GGUF_REPO
    [ "$1" != "$VISION" ] || at=$1
    [ -z "$NGRAM" ] || [ "$1" != "${SHARDS[1]}" ] || at=$NGRAM
    [ "$1" != "$DRAFT_FILE" ] || at=$DRAFT_DIR/$1 revision=$DRAFT_REVISION repo=${DRAFT_REPO:-$GGUF_REPO}
    echo "${HF_ENDPOINT:-https://huggingface.co}/$repo/resolve/$revision/$at"
}
part_bytes() { if [ -f "$1" ]; then stat -c %s "$1"; else echo 0; fi; }
if step models; then
    mkdir_p "$MODELS"
    FILES=("${SHARDS[@]}")
    [ -z "$VISION" ] || FILES+=("$VISION")
    [ -z "$DRAFT_FILE" ] || FILES+=("$DRAFT_FILE")
    # Every missing file's size first, so one disk check covers them all: the bytes their .part files still lack.
    sizes=() missing=0
    for i in "${!FILES[@]}"; do
        f=${FILES[$i]}
        path="$MODELS/$f"
        [ -e "$path" ] && continue
        url=$(shard_url "$f")
        size=$(curl_auth --silent --fail --location --head "$url" | tr -d '\r' | awk 'tolower($1) == "content-length:" { n = $2 } END { print n }')
        [ -n "$size" ] || die "could not reach $url (set HF_TOKEN if the repository needs one)."
        have=$(part_bytes "$path.part")
        [ "$have" -le "$size" ] || die "$path.part is larger than the file ($size bytes): delete it and run again."
        sizes[i]=$size
        missing=$((missing + size - have))
    done
    [ "$missing" = 0 ] || need_space "$MODELS" "$missing" "downloading the missing files of $QUANT"
    for i in "${!FILES[@]}"; do
        f=${FILES[$i]}
        path="$MODELS/$f"
        if [ -e "$path" ]; then
            verified "$path" "$f" || die "$path is not the expected file: move it away and run again to download it."
            continue
        fi
        url=$(shard_url "$f")
        size=${sizes[$i]}
        have=$(part_bytes "$path.part")
        if [ "$have" = "$size" ]; then  # complete (stopped while it was verified): nothing left to download
            echo "$path.part is complete ($((size / 1000000)) MB)"
        else
            echo "downloading $url to $path.part ($((size / 1000000000)) GB, resuming from $((have / 1000000)) MB)"
            curl_auth --fail --location --continue-at - --retry 5 --retry-delay 10 --progress-bar --output "$path.part" "$url"
            echo "wrote $path.part"
        fi
        verified "$path.part" "$f" || die "$path.part does not have the expected sha256: delete it and run again."
        mv "$path.part" "$path"  # same size and time: the stamp still matches
        echo "wrote $path"
    done
    write_launcher  # the server uses this model file from now on
fi

# ---- draft layer ----------------------------------------------------------------------------------------------------
if step draft && [ "$BUILD_DRAFT" = 0 ]; then
    echo "draft layer: ${DRAFT_FILE:-the multi-token-prediction block in $SHARD1}"
elif step draft; then
    draft="$SHARE/draft/draft-iq4.gguf"
    if [ -f "$draft" ] && [ -f "$SHARE/verified/draft-iq4.gguf" ]; then
        echo "draft layer: $draft is built"
    else
        mkdir_p "$SHARE/draft"
        if [ ! -x "$SHARE/draft-venv/bin/python" ]; then
            "$PYTHON" -m venv "$SHARE/draft-venv"
            echo "wrote $SHARE/draft-venv/"
        fi
        "$SHARE/draft-venv/bin/pip" install --quiet --disable-pip-version-check --no-deps --require-hashes \
            -r "$SRC/scripts/draft-requirements.txt"
        need_space "$SHARE/draft" 7000000000 "the draft layer (a 5.2 GB intermediate and the 1.48 GB file)"
        echo "building the draft layer from $BASE_REPO's 31 mtp tensors (range requests, about 5.2 GB)"
        "$SHARE/draft-venv/bin/python" "$SRC/tools/make_draft.py" "$SHARE/draft" --experts iq4 --bf16-only
        echo "wrote $SHARE/draft/draft-bf16.gguf"
        verified "$SHARE/draft/draft-bf16.gguf" draft-bf16.gguf ||
            die "the BF16 tensors from $BASE_REPO differ from the recorded ones: delete $SHARE/draft and run again."
        nice -n 10 "$SHARE/draft-venv/bin/python" "$SRC/tools/make_draft.py" "$SHARE/draft" --experts iq4
        echo "wrote $draft"
        if ! verified "$draft" draft-iq4.gguf; then  # the draft changes speed, never output
            echo "install.sh: warning: $draft's sha256 differs from the recorded build's; the BF16 input matched." >&2
            mkdir -p "$SHARE/verified"
            echo "unrecorded $(stat -c '%s %Y' "$draft")" >"$SHARE/verified/draft-iq4.gguf"
        fi
        rm -f "$SHARE/draft/draft-bf16.gguf" "$SHARE/draft/draft-bf16.done"
        echo "removed the BF16 intermediate (5.2 GB)"
    fi
fi

# ---- smoke test -----------------------------------------------------------------------------------------------------
if step smoke; then
    echo "smoke test: 16 greedy tokens from $MODELS/$SHARD1"
    echo "model: $MODELS/$SHARD1" >"$SHARE/smoke.log"
    wrapped "$PREFIX/bin/torch" run "$MODELS/$SHARD1" --tokens "$SMOKE_PROMPT" -n 16 --quiet >>"$SHARE/smoke.log" 2>&1 ||
        die "the smoke test failed: see $SHARE/smoke.log"
    echo "wrote $SHARE/smoke.log"
    got=$(sed -n 's/^generated tokens: //p' "$SHARE/smoke.log")
    [ "$got" = "$SMOKE_IDS" ] || die "the smoke test generated $got, expected $SMOKE_IDS ($SHARE/smoke.log)."
    echo "smoke test: the expected tokens from $SHARD1 ($QUANT)"
    if [ -n "$VISION" ]; then  # an image through the vision encoder
        gzip -dc "$SRC/tests/model/images/chart.ppm.gz" >"$SHARE/smoke-image.ppm"
        wrapped "$PREFIX/bin/torch" run "$MODELS/$SHARD1" --tokens "$SMOKE_IMAGE_PROMPT" -n 16 --quiet --prefill 4096 \
            --vision "$MODELS/$VISION" --image "$SHARE/smoke-image.ppm" >>"$SHARE/smoke.log" 2>&1 ||
            die "the image smoke test failed: see $SHARE/smoke.log"
        got=$(sed -n 's/^generated tokens: //p' "$SHARE/smoke.log" | tail -n 1)
        [ "$got" = "$SMOKE_IMAGE_IDS" ] ||
            die "the image smoke test generated $got, expected $SMOKE_IMAGE_IDS ($SHARE/smoke.log)."
        echo "smoke test: the expected tokens for an image through $VISION"
    fi
fi

cat <<EOF

installed. Start the server with:
  $PREFIX/bin/torch-server --context 16384
and talk to it at http://127.0.0.1:8080/v1 (docs/server.md).
EOF
