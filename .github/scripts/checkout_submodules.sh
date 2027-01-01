#!/usr/bin/env bash
# Backend-aware, shallow, parallel, URL-deduplicated git submodule checkout.
#
# Design goals:
#   1. Future-proof denylist (NOT allowlist): reads .gitmodules dynamically at
#      every level so any newly added upstream submodule is included by default.
#      Only strictly opposite-backend (and optionally test-only) submodules are
#      skipped.
#   2. Shallow + parallel + URL-deduplicated: fetches each pinned commit once
#      (--depth=1) into a per-canonical-URL bare cache under $RUNNER_TEMP, then
#      materializes self-contained submodules locally (no alternates pointing
#      outside the workspace, so Docker container mounts work cleanly).
#   3. Transient credentials only: passes SUBMODULE_TOKEN via `git -c` during
#      fetches to $GITHUB_SERVER_URL and never writes secrets to .git/config.

set -euo pipefail

REPO="."
BACKEND="all"
NO_TESTS=0
JOBS=8
CACHE_DIR=""

usage() {
  cat <<'EOF'
Usage: checkout_submodules.sh [options]
  --repo <dir>         PyTorch checkout directory (default: .)
  --backend <name>     xpu | cuda | rocm | all (default: all)
  --no-tests           Skip test/benchmark-only submodules (googletest, benchmark)
  --jobs <N>           Parallel fetch concurrency (default: 8)
  --cache-dir <dir>    Temporary bare cache dir (cleaned up on exit by default)
EOF
}

while (( $# > 0 )); do
  case "$1" in
    --repo) REPO="$2"; shift 2 ;;
    --backend) BACKEND="$2"; shift 2 ;;
    --no-tests) NO_TESTS=1; shift ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --cache-dir) CACHE_DIR="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "$BACKEND" in
  xpu|cuda|rocm|all) ;;
  *) echo "Invalid --backend '$BACKEND' (expected xpu|cuda|rocm|all)" >&2; exit 2 ;;
esac

REPO="$(cd "$REPO" && pwd)"

CLEANUP_CACHE=0
if [[ -z "$CACHE_DIR" ]]; then
  CACHE_DIR="$(mktemp -d "${RUNNER_TEMP:-/tmp}/pytorch-submod-cache.XXXXXX")"
  CLEANUP_CACHE=1
else
  mkdir -p "$CACHE_DIR"
fi

cleanup() {
  if (( CLEANUP_CACHE )); then
    rm -rf "$CACHE_DIR"
  fi
}
trap cleanup EXIT

# Transient auth header for private relative submodules hosted on $GITHUB_SERVER_URL.
AUTH_SERVER="${GITHUB_SERVER_URL:-}"
AUTH_SERVER="${AUTH_SERVER%/}"
AUTH_HEADER=""
if [[ -n "${SUBMODULE_TOKEN:-}" && -n "$AUTH_SERVER" ]]; then
  AUTH_B64="$(printf 'x-access-token:%s' "$SUBMODULE_TOKEN" | base64 | tr -d '\n\r')"
  AUTH_HEADER="AUTHORIZATION: basic ${AUTH_B64}"
fi

# Optional LAN pull-mirror base for large upstream submodules (Layer B).
# Automatically enabled on BakeLab Gitea runners unless SUBMODULE_MIRROR_BASE="".
if [[ -z "${SUBMODULE_MIRROR_BASE+x}" ]]; then
  if [[ "$AUTH_SERVER" == "https://gitea.int.bb.pub" ]]; then
    SUBMODULE_MIRROR_BASE="https://gitea.int.bb.pub/upstream-mirrors"
  else
    SUBMODULE_MIRROR_BASE=""
  fi
fi
SUBMODULE_MIRROR_BASE="${SUBMODULE_MIRROR_BASE%/}"

mirror_url_for() {
  local u="$1"
  [[ -n "$SUBMODULE_MIRROR_BASE" ]] || return 1
  local norm
  norm="$(printf '%s' "$u" | tr '[:upper:]' '[:lower:]')"
  norm="${norm%/}"
  norm="${norm%.git}"
  case "$norm" in
    https://github.com/rocm/composable_kernel)
      printf '%s/ROCm--composable_kernel.git\n' "$SUBMODULE_MIRROR_BASE" ;;
    https://github.com/nvidia/cutlass)
      printf '%s/NVIDIA--cutlass.git\n' "$SUBMODULE_MIRROR_BASE" ;;
    https://github.com/jwfromm/cutlass)
      printf '%s/jwfromm--cutlass.git\n' "$SUBMODULE_MIRROR_BASE" ;;
    https://github.com/intel/sycl-tla)
      printf '%s/intel--sycl-tla.git\n' "$SUBMODULE_MIRROR_BASE" ;;
    https://github.com/pytorch/fbgemm)
      printf '%s/pytorch--fbgemm.git\n' "$SUBMODULE_MIRROR_BASE" ;;
    https://github.com/meta-pytorch/mslk)
      printf '%s/meta-pytorch--MSLK.git\n' "$SUBMODULE_MIRROR_BASE" ;;
    *)
      return 1 ;;
  esac
}

hash_key() {
  local s="$1"
  if command -v sha256sum >/dev/null 2>&1; then
    printf '%s' "$s" | sha256sum | awk '{print substr($1, 1, 20)}'
  else
    printf '%s' "$s" | shasum -a 256 | awk '{print substr($1, 1, 20)}'
  fi
}

canonical_url_key() {
  local u="$1"
  u="$(printf '%s' "$u" | tr '[:upper:]' '[:lower:]')"
  u="${u%/}"
  u="${u%.git}"
  hash_key "$u"
}

resolve_url() {
  local parent_url="$1"
  local sub_url="$2"
  if [[ "$sub_url" != ./* && "$sub_url" != ../* ]]; then
    printf '%s\n' "$sub_url"
    return 0
  fi
  local base="${parent_url%/}"
  base="${base%.git}"
  local rel="$sub_url"
  while [[ "$rel" == ../* ]]; do
    base="${base%/*}"
    rel="${rel#../}"
  done
  while [[ "$rel" == ./* ]]; do
    rel="${rel#./}"
  done
  printf '%s/%s\n' "$base" "$rel"
}

# Denylist of submodules strictly unused by the selected backend.
# Any future upstream submodule NOT listed here is checked out automatically.
is_skipped() {
  local full_path="$1"

  # Upstream ROCm/aiter nested inside flash-attention is never used by PyTorch
  # (PyTorch uses top-level third_party/aiter on ROCm).
  if [[ "$full_path" == "third_party/flash-attention/third_party/aiter" ]]; then
    return 0
  fi

  if (( NO_TESTS )); then
    case "$full_path" in
      third_party/googletest|third_party/benchmark|*/googletest)
        return 0 ;;
    esac
  fi

  case "$BACKEND" in
    xpu)
      case "$full_path" in
        # Strictly CUDA-only
        third_party/cutlass|third_party/cudnn_frontend|third_party/mslk|third_party/flash-attention)
          return 0 ;;
        # Strictly ROCm-only
        third_party/composable_kernel|third_party/aiter)
          return 0 ;;
        # Opposite-backend nested submodules inside fbgemm (keep asmjit, cpuinfo, json)
        third_party/fbgemm/external/composable_kernel|third_party/fbgemm/external/cutlass|third_party/fbgemm/external/hipify_torch)
          return 0 ;;
      esac
      ;;
    cuda)
      case "$full_path" in
        # Strictly ROCm-only
        third_party/composable_kernel|third_party/aiter)
          return 0 ;;
        */composable_kernel|*/hipify_torch)
          return 0 ;;
      esac
      ;;
    rocm)
      case "$full_path" in
        # Strictly CUDA-only
        third_party/cutlass|third_party/cudnn_frontend|third_party/mslk|third_party/flash-attention)
          return 0 ;;
        third_party/fbgemm/external/cutlass)
          return 0 ;;
      esac
      ;;
    all)
      ;;
  esac

  return 1
}

with_url_lock() {
  local lock_path="$1"
  shift
  if command -v flock >/dev/null 2>&1; then
    (
      flock -x 9
      "$@"
    ) 9>"$lock_path"
  else
    local lock_dir="${lock_path}.d"
    while ! mkdir "$lock_dir" 2>/dev/null; do
      sleep 0.1
    done
    local rc=0
    "$@" || rc=$?
    rmdir "$lock_dir" 2>/dev/null || true
    return "$rc"
  fi
}

fetch_commit_into_cache() {
  local cache_git="$1"
  local url="$2"
  local sha="$3"
  local label="$4"

  if [[ ! -d "$cache_git/objects" ]]; then
    git init --bare -q "$cache_git"
  fi

  if git --git-dir="$cache_git" cat-file -e "${sha}^{commit}" 2>/dev/null; then
    git --git-dir="$cache_git" update-ref "refs/heads/pin-${sha}" "$sha"
    git --git-dir="$cache_git" symbolic-ref HEAD "refs/heads/pin-${sha}"
    echo "[cache hit] ${label} @ ${sha:0:12}"
    return 0
  fi

  local -a git_cmd=(git -c protocol.version=2 -c fetch.recurseSubmodules=false)
  if [[ -n "$AUTH_HEADER" && -n "$AUTH_SERVER" && "$url" == "${AUTH_SERVER}/"* ]]; then
    git_cmd+=(-c "http.${AUTH_SERVER}/.extraheader=${AUTH_HEADER}")
  fi

  local attempt err_log mirror_url
  err_log="${cache_git}.err"

  if mirror_url="$(mirror_url_for "$url" 2>/dev/null)"; then
    echo "[lan-mirror] ${label} (${mirror_url} @ ${sha:0:12})"
    if git -c protocol.version=2 -c fetch.recurseSubmodules=false --git-dir="$cache_git" \
      fetch --no-tags --depth=1 "$mirror_url" "${sha}:refs/heads/pin-${sha}" >"$err_log" 2>&1; then
      if git --git-dir="$cache_git" cat-file -e "${sha}^{commit}" 2>/dev/null; then
        git --git-dir="$cache_git" symbolic-ref HEAD "refs/heads/pin-${sha}"
        rm -f "$err_log"
        return 0
      fi
    fi
    echo "[lan-mirror miss] ${label} @ ${sha:0:12}, falling back to ${url}"
  fi

  for attempt in 1 2 3; do
    echo "[fetch #${attempt}] ${label} (${url} @ ${sha:0:12})"
    if "${git_cmd[@]}" --git-dir="$cache_git" fetch --no-tags --depth=1 "$url" "${sha}:refs/heads/pin-${sha}" >"$err_log" 2>&1; then
      if git --git-dir="$cache_git" cat-file -e "${sha}^{commit}" 2>/dev/null; then
        git --git-dir="$cache_git" symbolic-ref HEAD "refs/heads/pin-${sha}"
        rm -f "$err_log"
        return 0
      fi
    fi

    # Fallback 1: shallow default-branch fetch (handles servers without direct SHA want
    # when the pinned commit is a branch tip).
    if "${git_cmd[@]}" --git-dir="$cache_git" fetch --no-tags --depth=1 "$url" "+refs/heads/*:refs/remotes/origin/*" >"$err_log" 2>&1; then
      if git --git-dir="$cache_git" cat-file -e "${sha}^{commit}" 2>/dev/null; then
        git --git-dir="$cache_git" update-ref "refs/heads/pin-${sha}" "$sha"
        git --git-dir="$cache_git" symbolic-ref HEAD "refs/heads/pin-${sha}"
        rm -f "$err_log"
        return 0
      fi
    fi

    # Fallback 2: full fetch if the server does not allow shallow direct-SHA fetch
    # and the pinned commit is historical.
    if "${git_cmd[@]}" --git-dir="$cache_git" fetch --no-tags "$url" "+refs/heads/*:refs/remotes/origin/*" "+refs/tags/*:refs/tags/*" >"$err_log" 2>&1; then
      if git --git-dir="$cache_git" cat-file -e "${sha}^{commit}" 2>/dev/null; then
        git --git-dir="$cache_git" update-ref "refs/heads/pin-${sha}" "$sha"
        git --git-dir="$cache_git" symbolic-ref HEAD "refs/heads/pin-${sha}"
        rm -f "$err_log"
        return 0
      fi
    fi

    echo "[retry ${attempt}/3] failed fetching ${label} (${url} @ ${sha})" >&2
    tail -n 10 "$err_log" >&2 || true
    sleep $(( attempt * 3 ))
  done

  echo "ERROR: unable to fetch ${label} (${url} @ ${sha})" >&2
  cat "$err_log" >&2 || true
  rm -f "$err_log"
  return 1
}

fetch_worker() {
  local cache_git="$1"
  local lock_path="$2"
  local url="$3"
  local sha="$4"
  local label="$5"
  with_url_lock "$lock_path" fetch_commit_into_cache "$cache_git" "$url" "$sha" "$label"
}

checkout_level() {
  local parent_dir="$1"
  local prefix="$2"

  if [[ ! -f "$parent_dir/.gitmodules" ]]; then
    return 0
  fi

  local parent_origin
  parent_origin="$(git -C "$parent_dir" config --get remote.origin.url || true)"

  local -a names=()
  local -a paths=()
  local -a urls=()
  local -a shas=()
  local -a cache_gits=()
  local -a full_paths=()

  while IFS= read -r entry; do
    [[ -n "$entry" ]] || continue
    local key="${entry%% *}"
    local sub_path="${entry#* }"
    local sub_name="${key#submodule.}"
    sub_name="${sub_name%.path}"

    local full_path="$sub_path"
    if [[ -n "$prefix" ]]; then
      full_path="${prefix}/${sub_path}"
    fi

    if is_skipped "$full_path"; then
      echo "[skip] ${full_path} (backend=${BACKEND}, no_tests=${NO_TESTS})"
      continue
    fi

    local raw_url
    raw_url="$(git config --file "$parent_dir/.gitmodules" --get "submodule.${sub_name}.url")"
    local resolved_url
    resolved_url="$(resolve_url "$parent_origin" "$raw_url")"

    local sha
    sha="$(git -C "$parent_dir" ls-tree HEAD -- "$sub_path" | awk '$2 == "commit" {print $3}')"
    if [[ -z "$sha" ]]; then
      echo "WARNING: no gitlink found for ${full_path}; skipping" >&2
      continue
    fi

    local url_hash
    url_hash="$(canonical_url_key "$resolved_url")"
    local cache_git="${CACHE_DIR}/${url_hash}.git"

    names+=("$sub_name")
    paths+=("$sub_path")
    urls+=("$resolved_url")
    shas+=("$sha")
    cache_gits+=("$cache_git")
    full_paths+=("$full_path")
  done < <(git config --file "$parent_dir/.gitmodules" --get-regexp '^submodule\..*\.path$')

  local count="${#paths[@]}"
  if (( count == 0 )); then
    return 0
  fi

  # Phase 1: Parallel network fetch into per-URL bare caches (zero .git/config races).
  local -a pids=()
  local -a labels=()
  local i
  for (( i = 0; i < count; i++ )); do
    while (( ${#pids[@]} >= JOBS )); do
      local next_pid="${pids[0]}"
      local next_label="${labels[0]}"
      pids=("${pids[@]:1}")
      labels=("${labels[@]:1}")
      if ! wait "$next_pid"; then
        echo "ERROR: fetch failed for ${next_label}" >&2
        for rem in ${pids[@]+"${pids[@]}"}; do wait "$rem" 2>/dev/null || true; done
        return 1
      fi
    done

    fetch_worker "${cache_gits[$i]}" "${cache_gits[$i]}.lock" "${urls[$i]}" "${shas[$i]}" "${full_paths[$i]}" &
    pids+=("$!")
    labels+=("${full_paths[$i]}")
  done

  local failed=0
  for (( i = 0; i < ${#pids[@]}; i++ )); do
    if ! wait "${pids[$i]}"; then
      echo "ERROR: fetch failed for ${labels[$i]}" >&2
      failed=1
    fi
  done
  if (( failed )); then
    return 1
  fi

  # Phase 2: Sequential local-disk materialize from bare cache (self-contained,
  # zero external alternates, fully compatible with Docker volume mounts).
  for (( i = 0; i < count; i++ )); do
    local sub_name="${names[$i]}"
    local sub_path="${paths[$i]}"
    local resolved_url="${urls[$i]}"
    local sha="${shas[$i]}"
    local cache_git="${cache_gits[$i]}"
    local full_path="${full_paths[$i]}"

    git -C "$parent_dir" submodule init -- "$sub_path" >/dev/null
    git -C "$parent_dir" config "submodule.${sub_name}.url" "$cache_git"
    if [[ -e "$parent_dir/$sub_path/.git" ]]; then
      git -C "$parent_dir/$sub_path" remote set-url origin "$cache_git"
    fi
    git -c protocol.file.allow=always -C "$parent_dir" submodule update --no-fetch -- "$sub_path" 2>/dev/null \
      || git -c protocol.file.allow=always -C "$parent_dir" submodule update -- "$sub_path"

    # Restore canonical upstream URLs so .git/config and submodule remotes never
    # point at the ephemeral cache directory or contain credentials.
    git -C "$parent_dir" config "submodule.${sub_name}.url" "$resolved_url"
    git -C "$parent_dir/$sub_path" remote set-url origin "$resolved_url"

    local actual_sha
    actual_sha="$(git -C "$parent_dir/$sub_path" rev-parse HEAD)"
    if [[ "$actual_sha" != "$sha" ]]; then
      echo "ERROR: ${full_path} checked out ${actual_sha}, expected ${sha}" >&2
      return 1
    fi
    echo "[ok] ${full_path} @ ${actual_sha:0:12}"
  done

  # Phase 3: Recurse into initialized submodules that have their own .gitmodules.
  for (( i = 0; i < count; i++ )); do
    local sub_path="${paths[$i]}"
    local full_path="${full_paths[$i]}"
    if [[ -f "$parent_dir/$sub_path/.gitmodules" ]]; then
      checkout_level "$parent_dir/$sub_path" "$full_path"
    fi
  done
}

start_ts="$(date +%s)"
echo "=== checkout_submodules: repo=${REPO} backend=${BACKEND} no_tests=${NO_TESTS} jobs=${JOBS} ==="
checkout_level "$REPO" ""
end_ts="$(date +%s)"
echo "=== checkout_submodules finished in $(( end_ts - start_ts ))s ==="
