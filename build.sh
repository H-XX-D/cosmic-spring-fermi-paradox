#!/usr/bin/env bash
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
src="$here/paper/cosmic_spring_fermi_paradox.tex"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

cd "$here/paper"
for pass in 1 2 3; do
  pdflatex -interaction=nonstopmode -halt-on-error -output-directory="$tmp" "$src" > "$tmp/pass$pass.out" 2>&1
  if [ "$pass" -ge 2 ] && ! grep -q "Rerun to get" "$tmp/cosmic_spring_fermi_paradox.log"; then
    break
  fi
done

cp "$tmp/cosmic_spring_fermi_paradox.pdf" "$here/paper/cosmic_spring_fermi_paradox.pdf"
echo "Built paper/cosmic_spring_fermi_paradox.pdf ($pass passes)."
