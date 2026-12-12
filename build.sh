#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/paper"
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
mkdir -p ../output/pdf
cp main.pdf ../output/pdf/After_the_Bottle_Slips.pdf
