#!/bin/sh
# usage: sh accept.sh model.npz [val|test] [sources]   runs the four parts side by side
m=$1; sp=${2:-val}; so=${3:-1}; n=$(basename "$m" .npz)
mkdir -p reports
for p in people view tight demo; do
  uv run --no-sync python -m cursorial.lab.accept --model "$m" --split $sp --sources $so --part $p --out reports/accept_${n}_${sp}_$p.json > reports/accept_${n}_${sp}_$p.txt 2>&1 &
done; wait
cat reports/accept_${n}_${sp}_people.txt reports/accept_${n}_${sp}_view.txt reports/accept_${n}_${sp}_tight.txt reports/accept_${n}_${sp}_demo.txt
