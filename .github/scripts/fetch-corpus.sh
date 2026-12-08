#!/usr/bin/env bash
# Fetch the frozen corpus and points into work/corpus and work/points.
# From a published corpus release (CORPUS_TAG), or from a collect run's
# `corpus` artifact (CORPUS_RUN, a run id), so a corpus can be used before
# its draft release is published. Exactly one of the two must be set.
# Needs GH_TOKEN and GITHUB_REPOSITORY; reading an artifact needs `actions: read`.
set -euo pipefail

if [ -n "${CORPUS_TAG:-}" ] && [ -n "${CORPUS_RUN:-}" ]; then
  echo "give corpus_tag or corpus_run, not both" >&2; exit 1
fi
mkdir -p work/corpus work/points
if [ -n "${CORPUS_RUN:-}" ]; then
  gh run download "$CORPUS_RUN" --repo "$GITHUB_REPOSITORY" --name corpus --dir release
  mv release/corpus/*.json work/corpus/
  mv release/points/*.json work/points/
elif [ -n "${CORPUS_TAG:-}" ]; then
  gh release download "$CORPUS_TAG" --repo "$GITHUB_REPOSITORY" --pattern '*.json' --dir release
  for f in release/corpus-*.json; do mv "$f" "work/corpus/${f#release/corpus-}"; done
  for f in release/points-*.json; do [ -e "$f" ] && mv "$f" "work/points/${f#release/points-}"; done
else
  echo "give corpus_tag or corpus_run" >&2; exit 1
fi
rm -rf release
