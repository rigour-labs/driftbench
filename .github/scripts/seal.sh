#!/usr/bin/env bash
# Seal a repo job's run records and results to the requester's RSA public key
# (SEAL_TO: the PEM, base64-encoded on one line), so a private run on this
# public repository uploads nothing readable. Writes sealed/<slug>.tgz.enc
# (AES-256-CBC, PBKDF2) and sealed/<slug>.key.enc (the random AES passphrase,
# RSA-OAEP-SHA256). Only the holder of the private key can open them:
#
#   openssl pkeyutl -decrypt -inkey private.pem -pkeyopt rsa_padding_mode:oaep \
#     -pkeyopt rsa_oaep_md:sha256 -in <slug>.key.enc -out <slug>.key
#   openssl enc -d -aes-256-cbc -pbkdf2 -iter 200000 -pass file:<slug>.key \
#     -in <slug>.tgz.enc | tar -xz
#
# Usage: seal.sh <run name> <repo slug>
set -euo pipefail
name=$1 slug=$2
umask 077
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
printf '%s' "$SEAL_TO" | base64 -d > "$tmp/to.pem"
openssl pkey -pubin -in "$tmp/to.pem" -noout
mkdir -p sealed "work/runs/$name" "results/$name"
tar -czf "$tmp/plain.tgz" --exclude="work/runs/$name/_scratch" "work/runs/$name" "results/$name"
openssl rand -hex 32 > "$tmp/pass"
openssl enc -aes-256-cbc -pbkdf2 -iter 200000 -salt -pass "file:$tmp/pass" -in "$tmp/plain.tgz" -out "sealed/$slug.tgz.enc"
openssl pkeyutl -encrypt -pubin -inkey "$tmp/to.pem" -pkeyopt rsa_padding_mode:oaep -pkeyopt rsa_oaep_md:sha256 \
  -in "$tmp/pass" -out "sealed/$slug.key.enc"
