#!/usr/bin/env bash
if [[ "$OSTYPE" == "linux"* ]]; then
  echo '================================================================================'
  echo '                  RUNNING BUILD_MANYLINUX ON LINUX HOST...                      '
  echo '================================================================================'
  if command -v docker >/dev/null 2>&1; then
    CONTAINER_ENGINE='docker'
    USER_ARGS=(-u "$(id -u "${USER}")":"$(id -g "${USER}")")
    VOL_OPTS=''
  elif command -v podman >/dev/null 2>&1; then
    # shellcheck disable=SC2034
    CONTAINER_ENGINE='podman'
    # Keep host UID/GID mapping intact inside rootless podman
    # shellcheck disable=SC2034
    USER_ARGS=(--userns=keep-id)
    # Add :Z for SELinux relabeling on Fedora/RHEL hosts
    # shellcheck disable=SC2034
    VOL_OPTS=':Z'
  else
    echo 'ERROR: Neither docker nor podman found in PATH. Aborting...' >&2
    exit 1
  fi

  arch=$(uname -m)
  # Latest version with setuptools available
  tag='2025.08.15-1'
  mkdir -p build_manylinux
  cp build_manylinux.py build_manylinux/.

  # Download libGLU with Git LFS and authentication
  token=$(gh auth token)

  for lib in mesa-libGLU-9.0.0-4.el7 mesa-libGLU-devel-9.0.0-4.el7; do
    file="$lib.$(uname -m).tar.gz"
    pointer=$(curl -fsSL -H "Authorization: Bearer $token" \
      -H "Accept: application/vnd.github.raw" \
      "https://api.github.com/repos/hopr-framework/python-gmsh/contents/$file?ref=main")

    oid=$(sed -n 's/^oid sha256://p' <<<"$pointer")
    size=$(sed -n 's/^size //p' <<<"$pointer")

    url=$(curl -fsSL -u "$token:" \
      -H "Accept: application/vnd.git-lfs+json" \
      -H "Content-Type: application/vnd.git-lfs+json" \
      -d "{\"operation\":\"download\",\"objects\":[{\"oid\":\"$oid\",\"size\":$size}]}" \
      https://github.com/hopr-framework/python-gmsh.git/info/lfs/objects/batch |
      jq -r '.objects[0].actions.download.href')

    curl -fsSL "$url" -o "build_manylinux/$file"
  done

  "${CONTAINER_ENGINE}" run "${USER_ARGS[@]}" -e PYTHONUNBUFFERED=1 --rm \
    -v "$(pwd)/patches:/patches${VOL_OPTS}" \
    -v "$(pwd)/build_manylinux:/io${VOL_OPTS}" \
    "quay.io/pypa/manylinux2014_${arch}:${tag}" /io/build_manylinux.py
elif [[ "$OSTYPE" == "darwin"* ]]; then
  echo '================================================================================'
  echo '                    RUNNING BUILD_MACOS ON MACOS HOST...                        '
  echo '================================================================================'
  python3 build_macos.py
else
  echo '================================================================================'
  echo '                UNSUPPORTED CONTAINER HOST DETECTED. ABORTING...                '
  echo '================================================================================'
fi
