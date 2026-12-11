#!/bin/bash
set -e

VERSION=$1

echo "→ Version: $VERSION"

if [ -z "$VERSION" ]; then
  echo "Usage: ./deploy.sh <version>"
  exit 1
fi

DOCKERHUB_USERNAME="doctorayaipoc"
DOCKERHUB_PASSWORD=""
DOCKER_REPOSITORY="doctoray-ai"

echo "→ Logging into DockerHub..."
echo "$DOCKERHUB_PASSWORD" | docker login --username "$DOCKERHUB_USERNAME" --password-stdin

echo "→ Pulling image v$VERSION..."
docker pull $DOCKERHUB_USERNAME/$DOCKER_REPOSITORY:v$VERSION

echo "→ Updating VERSION in .env..."
sed -i "s/^VERSION=.*/VERSION=v$VERSION/" /home/doctoray.dev.innvonix.in/ai-poc/.env
sed -i "s/^IMAGE_TAG=.*/IMAGE_TAG=v$VERSION/" /home/doctoray.dev.innvonix.in/ai-poc/.env

echo "→ Export current logs..."
docker-compose logs --timestamps --no-color doctoray-ai > logs/ai-poc_$(date +%F).log 2>&1

echo "→ Stopping old containers..."
docker-compose -f /home/doctoray.dev.innvonix.in/ai-poc/docker-compose.yml stop

echo "→ Starting new containers — restarting frontend service..."
docker-compose -f /home/doctoray.dev.innvonix.in/ai-poc/docker-compose.yml up -d

echo "→ Verifying containers..."
sleep 5

if ! docker-compose -f /home/doctoray.dev.innvonix.in/ai-poc/docker-compose.yml ps | grep -q "Up"; then
  echo "❌ Container failed to start"
  exit 1
fi

echo "✅ Version $VERSION deployed successfully"
