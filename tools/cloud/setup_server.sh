#!/usr/bin/env bash
# Set up a fresh Ubuntu 24.04 cloud server (e.g. Hetzner CCX43) for the v2 grid.
#
# Run as root, once, right after the first login:
#   curl -fsSL <raw URL of this file> -o setup_server.sh   (or paste it)
#   bash setup_server.sh                       # clones tag v2-freeze
#   bash setup_server.sh <repo_url> <branch>   # another source
#
# What it does:
#   1. SSH: key login only (no passwords, root only with a key).
#   2. Installs python3-venv, git, tmux, htop.
#   3. Clones the repo into /root/paper-v2 and installs the pinned requirements
#      (CPU-only PyTorch, eclipse-sumo 1.26 from pip).
#   4. Generates the scenario files and runs the test suite.
# It does not start any training; see the printed next steps.
set -euo pipefail

REPO="${1:-https://github.com/BoulosBoulos/physics-informed-auxiliary-critics.git}"
REF="${2:-v2-freeze}"
DIR=/root/paper-v2

echo "== 1/4 SSH: key login only"
cat > /etc/ssh/sshd_config.d/00-keys-only.conf <<'EOF'
PasswordAuthentication no
KbdInteractiveAuthentication no
PermitRootLogin prohibit-password
EOF
systemctl reload ssh || systemctl reload sshd
sshd -T 2>/dev/null | grep -E "^(passwordauthentication|permitrootlogin)" || true

echo "== 2/4 packages"
export DEBIAN_FRONTEND=noninteractive
apt-get update -q
apt-get install -y -q python3-venv python3-pip git tmux htop
# System libraries the pip SUMO binary links against (missing on a minimal image,
# 5 Dec); the rest (Xft, GLU, Xcursor, Xrandr, Xfixes, fontconfig) ship inside the wheel
apt-get install -y -q libx11-6 libxext6 libxrender1 libgl1

echo "== 3/4 code and Python environment"
if [ ! -d "$DIR/.git" ]; then
  git clone --branch "$REF" "$REPO" "$DIR"
fi
cd "$DIR"
git log --oneline -1
python3 -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
pip install -q --upgrade pip
pip install -q torch --index-url https://download.pytorch.org/whl/cpu
pip install -q -r requirements.txt pytest
SUMO_HOME="$(python -c 'import sumo; print(sumo.SUMO_HOME)')"
export SUMO_HOME
grep -q "paper-v2/.venv" /root/.bashrc || cat >> /root/.bashrc <<EOF
cd $DIR && source $DIR/.venv/bin/activate
export SUMO_HOME="$SUMO_HOME"
EOF
sumo --version | head -1

echo "== 4/4 scenarios and tests"
python tools/prepare_scenarios.py
python -m pytest -q tests

cat <<EOF

Setup finished. Next (inside tmux, so closing the laptop does not stop it):
  tmux new -s grid
  python experiments/pde/run_v2_grid.py --smoke --parallel 11      # ~3 min check
  python experiments/pde/run_v2_grid.py --grid c1 c2 --parallel 16 2>&1 | tee grid.log
  # follow-up (docs/FOLLOWUP_V2.md), with: bash setup_server.sh <repo_url> v2-fixes
  python experiments/pde/run_v2_grid.py --grid fu_a fu_b fu_c fu_d --smoke --parallel 14
  python experiments/pde/run_v2_grid.py --grid fu_a fu_b fu_c fu_d --parallel 16 2>&1 | tee fu.log
Detach with Ctrl-b then d; reattach later with: tmux attach -t grid
EOF
