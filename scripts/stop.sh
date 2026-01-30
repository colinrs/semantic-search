#!/bin/bash
# ============================================================
# 语义搜索系统停止脚本
# ============================================================

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
BLUE='\033[0;34m'
NC='\033[0m'

info() { echo -e "${BLUE}[INFO]${NC} $1"; }
success() { echo -e "${GREEN}[SUCCESS]${NC} $1"; }

echo ""
echo "============================================================"
echo "       语义搜索系统 - 停止服务"
echo "============================================================"
echo ""

info "停止所有 Docker 服务..."

if docker compose version &> /dev/null; then
    docker compose down
else
    docker-compose down
fi

success "所有服务已停止"
echo ""
