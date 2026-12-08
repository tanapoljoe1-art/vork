#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 2 ]]; then
    echo "Usage: $0 REPO NEW_WORK_DIRECTORY [--sweep] [--scene ID ...] [--engine ENGINE ...]" >&2
    exit 2
fi
repo=$(cd "$1" && pwd)
mkdir "$2"
work=$(cd "$2" && pwd)
shift 2
sweep=
replay=()
selectors=()
while (($#)); do
    arg=$1
    shift
    if [[ $arg == --sweep ]]; then
        sweep=1
    elif [[ $arg == --vork-commit ]]; then
        replay+=("$arg" "${1:?--vork-commit requires a commit}")
        shift
    elif [[ $arg == --vork-commit=* ]]; then
        replay+=("$arg")
    else
        selectors+=("$arg")
    fi
done
set -- ${selectors[@]+"${selectors[@]}"}
here=$(cd "$(dirname "$0")" && pwd)
cd "$work"

# Keep installed browsers and bundle caches inside this benchmark's directory.
cp "$here"/{package.json,package-lock.json,bundle.mjs,draw.mjs,remotion.mjs,hyperframes.mjs,prepare.py,scenes.py,engines.json,run.py} .
cp -R "$here/inputs" .
prepare=(uv run --no-project --python 3.12 --with fonttools==4.61.1 python prepare.py "$repo" prepared)
browser_engines=$("${prepare[@]}" --browser-engines "$@")
if [[ -n $browser_engines ]]; then
    npm ci --no-audit --no-fund
fi
if [[ $browser_engines == *remotion* ]]; then
    ./node_modules/.bin/remotion browser ensure --quiet
    if [[ -n "$sweep" && $(uname -s) == Linux ]]; then
        node --input-type=module -e 'import {ensureBrowser} from "@remotion/renderer"; await ensureBrowser({chromeMode: "chrome-for-testing"});'
    fi
fi
unset HYPERFRAMES_BROWSER_PATH
if [[ $browser_engines == *hyperframes* ]]; then
    chrome=158.0.8127.88
    ./node_modules/.bin/browsers install "chrome-headless-shell@$chrome" --path "$work/chromium"
    HYPERFRAMES_BROWSER_PATH=$(find "$work/chromium" -type f -name chrome-headless-shell | head -n 1)
    export HYPERFRAMES_BROWSER_PATH
    "$HYPERFRAMES_BROWSER_PATH" --version
    export HYPERFRAMES_CACHE_DIR="$work/hyperframes-cache"
fi
export DO_NOT_TRACK=1
"${prepare[@]}" "$@"
if [[ -n "$sweep" ]]; then
    set -- --sweep "$@"
fi
exec uv run --no-project --python 3.12 python -u run.py prepared evidence "$@" ${replay[@]+"${replay[@]}"}
