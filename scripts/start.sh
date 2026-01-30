#!/bin/bash
# ============================================================
# 语义搜索系统一键启动脚本
# ============================================================

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 打印带颜色的消息
info() { echo -e "${BLUE}[INFO]${NC} $1"; }
success() { echo -e "${GREEN}[SUCCESS]${NC} $1"; }
warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
error() { echo -e "${RED}[ERROR]${NC} $1"; }

# 检查 Docker 是否安装
check_docker() {
    if ! command -v docker &> /dev/null; then
        error "Docker 未安装，请先安装 Docker"
        exit 1
    fi
    if ! command -v docker-compose &> /dev/null && ! docker compose version &> /dev/null; then
        error "Docker Compose 未安装，请先安装 Docker Compose"
        exit 1
    fi
    success "Docker 环境检查通过"
}

# 创建数据目录
create_data_dirs() {
    info "创建数据目录..."
    mkdir -p data/etcd data/minio data/milvus data/elasticsearch data/redis
    # 设置 Elasticsearch 目录权限
    chmod -R 777 data/elasticsearch 2>/dev/null || true
    success "数据目录创建完成"
}

# 启动基础设施服务
start_infrastructure() {
    info "启动基础设施服务 (Milvus, Elasticsearch, Redis)..."
    
    # 使用 docker compose 或 docker-compose
    if docker compose version &> /dev/null; then
        docker compose up -d
    else
        docker-compose up -d
    fi
    
    success "Docker 服务启动命令已执行"
}

# 等待服务就绪
wait_for_services() {
    info "等待服务就绪..."
    
    # 等待 Elasticsearch
    info "等待 Elasticsearch..."
    for i in {1..30}; do
        if curl -s http://localhost:9200/_cluster/health > /dev/null 2>&1; then
            success "Elasticsearch 已就绪"
            break
        fi
        if [ $i -eq 30 ]; then
            error "Elasticsearch 启动超时"
            exit 1
        fi
        sleep 2
    done
    
    # 等待 Milvus
    info "等待 Milvus..."
    for i in {1..60}; do
        if curl -s http://localhost:9091/healthz > /dev/null 2>&1; then
            success "Milvus 已就绪"
            break
        fi
        if [ $i -eq 60 ]; then
            error "Milvus 启动超时"
            exit 1
        fi
        sleep 2
    done
    
    # 等待 Redis
    info "等待 Redis..."
    for i in {1..10}; do
        if redis-cli -h localhost ping > /dev/null 2>&1 || docker exec semantic-search-redis redis-cli ping > /dev/null 2>&1; then
            success "Redis 已就绪"
            break
        fi
        if [ $i -eq 10 ]; then
            warn "Redis 可能未就绪，但继续执行"
        fi
        sleep 1
    done
}

# 初始化 Milvus Collection
init_milvus() {
    info "初始化 Milvus Collection..."
    if [ -f "scripts/init_milvus.py" ]; then
        python scripts/init_milvus.py || warn "Milvus 初始化脚本执行失败，可能 Collection 已存在"
    fi
    success "Milvus 初始化完成"
}

# 显示服务状态
show_status() {
    echo ""
    echo "============================================================"
    success "所有服务已启动！"
    echo "============================================================"
    echo ""
    echo "服务访问地址："
    echo "  - Milvus:        localhost:19530"
    echo "  - Elasticsearch: http://localhost:9200"
    echo "  - Redis:         localhost:6379"
    echo "  - MinIO Console: http://localhost:9001 (minioadmin/minioadmin)"
    echo ""
    echo "下一步操作："
    echo "  1. 安装 Python 依赖: pip install -r requirements.txt"
    echo "  2. 导入示例数据:     python scripts/seed_data.py"
    echo "  3. 启动应用:         flask run --host=0.0.0.0 --port=5000"
    echo ""
}

# 主函数
main() {
    echo ""
    echo "============================================================"
    echo "       语义搜索系统 - 一键启动脚本"
    echo "============================================================"
    echo ""
    
    check_docker
    create_data_dirs
    start_infrastructure
    wait_for_services
    show_status
}

# 执行主函数
main "$@"
