#!/usr/bin/env sh
# Offline regression test. Run with sh tests/test_download_model.sh.
set -eu
cd "$(dirname "$0")/.."
root=$(mktemp -d)
trap 'rm -rf "$root"' EXIT
mkdir -p "$root/bin" "$root/scripts" "$root/models"

# Use the real checksum tool with a tiny fixture in place of the model.
digest=$(printf verified | sha256sum | cut -d ' ' -f 1)
sed "s/[0-9a-f]\{64\}/$digest/" scripts/download_model.sh > "$root/scripts/download_model.sh"
cat > "$root/bin/curl" <<'EOF'
#!/usr/bin/env sh
while [ "$#" -gt 0 ]; do
    if [ "$1" = "-o" ]; then
        printf '%s' "$payload" > "$2"
        exit "$status"
    fi
    shift
done
exit 2
EOF
chmod +x "$root/bin/curl"
export PATH="$root/bin:$PATH"
cd "$root"
model=models/yolox_s.onnx
printf previous > "$model"

expect_failure() {
    if payload=$1 status=$2 sh scripts/download_model.sh; then
        echo "Unexpected success for invalid download" >&2
        exit 1
    fi
    test "$(cat "$model")" = previous
    test "$(ls -A models)" = yolox_s.onnx
}

expect_failure bad 0       # Successful transfer, checksum mismatch.
expect_failure verified 18 # Transfer failure must stop even with matching bytes.
payload=verified status=0 sh scripts/download_model.sh
test "$(cat "$model")" = verified
test "$(ls -A models)" = yolox_s.onnx
