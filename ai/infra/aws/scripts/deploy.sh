#!/usr/bin/env bash
# Run ON the instance by SSM Run Command (from the GitHub Actions deploy job). Deploys the image tag stored in SSM, waits until /ready, and
# rolls back to the previous tag if the new one does not become ready.
set -euo pipefail
APP=/opt/proctth; cd "$APP"
REGION="$(curl -fsS -H "X-aws-ec2-metadata-token: $(curl -fsS -X PUT -H 'X-aws-ec2-metadata-token-ttl-seconds: 60' http://169.254.169.254/latest/api/token)" http://169.254.169.254/latest/meta-data/placement/region)"
export AWS_DEFAULT_REGION="$REGION"
ACCOUNT="$(aws sts get-caller-identity --query Account --output text)"
REPO="${ECR_REPOSITORY:-proctth-ai-service}"
ECR="$ACCOUNT.dkr.ecr.$REGION.amazonaws.com/$REPO"
touch /run/proctth-deploy.lock; trap 'rm -f /run/proctth-deploy.lock' EXIT
TAG="$(aws ssm get-parameter --name /proctth/ai/image_tag --query Parameter.Value --output text)"
BUNDLE="$(aws ssm get-parameter --name /proctth/ai/bundle_s3 --query Parameter.Value --output text)"     # s3://bucket/releases/<tag>/bundle.tgz
PREV="$(cat .current_tag 2>/dev/null || true)"
aws s3 cp "$BUNDLE" /tmp/bundle.tgz && tar xzf /tmp/bundle.tgz -C "$APP"
cp "$APP"/infra/aws/systemd/* /etc/systemd/system/ && systemctl daemon-reload && systemctl enable proctth-ai.service proctth-idle.timer && systemctl start proctth-idle.timer
chmod +x "$APP"/infra/aws/scripts/*.sh
aws secretsmanager get-secret-value --secret-id proctth/ai/env --query SecretString --output text > "$APP/.env.new" && install -m 600 "$APP/.env.new" "$APP/.env" && rm -f "$APP/.env.new"
aws ecr get-login-password | docker login --username AWS --password-stdin "$ACCOUNT.dkr.ecr.$REGION.amazonaws.com"
wait_ready() { for i in $(seq 1 120); do curl -fsS -m 4 http://127.0.0.1:8080/ready >/dev/null 2>&1 && return 0; sleep 5; done; return 1; }
up() { AI_IMAGE="$ECR:$1" docker compose pull ai-service && AI_IMAGE="$ECR:$1" docker compose up -d --remove-orphans; echo "AI_IMAGE=$ECR:$1" > "$APP/.image"; }
echo "deploying $TAG (previous: ${PREV:-none})"
if up "$TAG" && wait_ready; then
  echo "$TAG" > .current_tag; [ -n "$PREV" ] && echo "$PREV" > .previous_tag; echo "deployed $TAG"; exit 0
fi
echo "NEW VERSION NOT READY: rolling back to ${PREV:-<none>}" >&2
if [ -n "$PREV" ]; then up "$PREV" && wait_ready && echo "rolled back to $PREV" >&2; fi
exit 1
