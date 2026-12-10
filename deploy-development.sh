#!/bin/bash
set -e

# Required (injected by Jenkins):
#   KEYFILE              - path to SSH private key
#   DEPLOY_VERSION       - version to deploy e.g. 1.0.0 (image tag: v1.0.0)
#
# Optional:
#   AWS_REGION           - default: eu-west-1
#   DOCKERHUB_USERNAME   - DOCKERHUB account username
#   DOCKER_REPOSITORY    - default: doctoray-ai
#   DEV_HOST             - innvonix.in
#   DEV_USER             - default: docto5777
#   DEV_DEPLOY_PATH      - default: /home/doctoray.dev.innvonix.in/ai-poc

SSH_KEY="${KEYFILE:?KEYFILE must be set}"
DEPLOY_VERSION="${DEPLOY_VERSION:#v1.0.0}"

DOCKERHUB_USERNAME="${DOCKERHUB_USERNAME:?DOCKERHUB_USERNAME must be set}"
DOCKERHUB_PASSWORD="${DOCKERHUB_PASSWORD:?DOCKERHUB_PASSWORD must be set}"
DOCKER_REPOSITORY="${DOCKER_REPOSITORY:-doctoray-ai}"
DEV_HOST="${DEV_HOST:?DEV_HOST must be set}"
DEV_USER="${DEV_USER:-ubuntu}"
DEV_DEPLOY_PATH="${DEV_DEPLOY_PATH:-/home/doctoray.dev.innvonix.in/ai-poc}"
NODE_VERSION="${NODE_VERSION:-22.23.4}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

VERSION_IMAGE_TAG="v${DEPLOY_VERSION}"
VERSION_IMAGE="${DOCKERHUB_USERNAME}/${DOCKER_REPOSITORY}:${VERSION_IMAGE_TAG}"

echo "==> [DEV] Starting Deployment"
echo "    Version: ${DEPLOY_VERSION}"
echo "    Service: ${DEPLOY_SERVICE:-<full deploy>}"
echo "    Image:   ${VERSION_IMAGE}"
echo "    Note:    no VPS deploy — pull manually on the development server"

echo "==> [DEV] Logging in to DockerHub..."
echo "$DOCKERHUB_PASSWORD" | docker login --username "$DOCKERHUB_USERNAME" --password-stdin

echo "==> [DEV] Building and pushing Docker image..."
docker build --no-cache -t "$VERSION_IMAGE" .
docker push "$VERSION_IMAGE"

echo "==> [DEV] Deploying to VPS..."
ssh -i "$SSH_KEY" -o StrictHostKeyChecking=no \
    "${DEV_USER}@${DEV_HOST}" \
    "cd ${DEV_DEPLOY_PATH} && bash ./deploy.sh '${DEPLOY_VERSION}'"

echo "==> [DEV] Cleaning up local Docker image..."
docker rmi "$VERSION_IMAGE" || true
docker image prune -f

echo "==> [DEV] Deployment complete!"
