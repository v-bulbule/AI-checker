#!/usr/bin/env bash
# EC2 user data for the GPU instance (Ubuntu 22.04 "Deep Learning Base GPU AMI": NVIDIA driver, Docker and the NVIDIA Container Toolkit included).
# Run once at first launch; afterwards bake an AMI so models and images are already on the disk (fast cold start).
set -euxo pipefail
mkdir -p /opt/proctth && cd /opt/proctth
apt-get update -y && apt-get install -y awscli jq curl
systemctl enable --now docker
# The deploy job (GitHub Actions -> SSM) puts the compose bundle, .env and image here; see docs/AWS_DEPLOYMENT.md.
install -m 755 /dev/null /opt/proctth/.keep
