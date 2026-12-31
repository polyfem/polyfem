#!/usr/bin/env bash
# Convert all old input files of a folder: x.json -> x.v2.json. The old files are kept.
# usage: convert_all_jsons.sh FOLDER
converter="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/json_converter.py"

find "${1:?usage: convert_all_jsons.sh FOLDER}" -name '*.json' ! -name '*.v2.json' -type f | while IFS= read -r f; do
    echo "Converting $f -> ${f%.json}.v2.json"
    python3 "$converter" "$f" "${f%.json}.v2.json" || echo "Unable to convert $f" >&2
done
