#!/usr/bin/env bash
set -euo pipefail

if [ "${1:-}" = --help ] || [ "$#" -eq 0 ]; then
    echo "Usage: bash PLUGIN.run --index N [--plugin NAME] [--replace] [--root DIR]"
    echo "       bash PLUGIN.run --extract EMPTY_DIRECTORY"
    echo "Install between exams. N must be at least 50. See the included manual."
    exit 0
fi

root=""
base="/export/home/sdc/pulserver"
previous=""
for argument in "$@"; do
    case "$previous" in
        --root) root="$argument" ;;
        --base-dir) base="$argument" ;;
    esac
    previous="$argument"
done

temporary="$(mktemp -d)"
trap 'rm -rf -- "$temporary"' EXIT
line="$(awk '/^__PAYLOAD_BELOW__$/ {print NR + 1; exit}' "$0")"
tail -n +"$line" "$0" > "$temporary/payload.tar.gz"
echo "@PAYLOAD_SHA256@  $temporary/payload.tar.gz" | sha256sum -c -
mkdir "$temporary/payload"
tar -xzf "$temporary/payload.tar.gz" -C "$temporary/payload"
if [ "${1:-}" = --extract ]; then
    [ "$#" -eq 2 ] || { echo "--extract requires one empty directory" >&2; exit 1; }
    mkdir -- "$2"
    cp -R "$temporary/payload/." "$2/"
    echo "Extracted into $2"
    exit 0
fi
environment="$(readlink -f "$root$base/bin/EnvPulserver")"
[ -x "$environment/bin/python" ] || { echo "Install the interpreter first: no EnvPulserver" >&2; exit 1; }
"$environment/bin/python" "$temporary/payload/install_plugin.py" "$@"
exit 0
__PAYLOAD_BELOW__
