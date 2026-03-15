# Makefile for Medical Coding Intelligence Platform
# Provides convenient commands for development and deployment

.PHONY: help install dev test lint format clean docker-build docker-up docker-down k8s-deploy

# Default target
help:
	@echo "Medical Coding Intelligence Platform - Available Commands"
	@echo ""
	@echo "Development:"
	@echo "  make install       - Install all dependencies"
	@echo "  make dev           - Start development servers"
	@echo "  make dev-backend   - Start backend only"
	@echo "  make dev-frontend  - Start frontend only"
	@echo "  make test          - Run all tests"
	@echo "  make lint          - Run linters"
	@echo "  make format        - Format code"
	@echo ""
	@echo "Docker:"
	@echo "  make docker-build  - Build Docker images"
	@echo "  make docker-up     - Start Docker Compose"
	@echo "  make docker-down   - Stop Docker Compose"
	@echo "  make docker-logs   - View Docker logs"
	@echo "  make docker-clean  - Remove containers and images"
	@echo ""
	@echo "Kubernetes:"
	@echo "  make k8s-deploy    - Deploy to Kubernetes"
	@echo "  make k8s-status    - Check deployment status"
	@echo "  make k8s-logs      - View pod logs"
	@echo "  make k8s-delete    - Delete deployment"
	@echo ""
	@echo "Utilities:"
	@echo "  make clean         - Clean build artifacts"
	@echo "  make docs          - Generate documentation"

# =============================================================================
# Development
# =============================================================================

install:
	@echo "📦 Installing dependencies..."
	pip install -r backend/requirements.txt
	pip install -r frontend/requirements.txt
	@echo "✅ Dependencies installed"

dev:
	@echo "🚀 Starting development servers..."
	@make -j2 dev-backend dev-frontend

dev-backend:
	@echo "🔧 Starting backend server..."
	cd backend && python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

dev-frontend:
	@echo "🎨 Starting frontend server..."
	cd frontend && streamlit run app.py --server.port 8501

test:
	@echo "🧪 Running tests..."
	cd backend && python -m pytest tests/ -v --cov=app --cov-report=term-missing
	@echo "✅ Tests complete"

lint:
	@echo "🔍 Running linters..."
	cd backend && python -m flake8 app/ --max-line-length=100
	cd backend && python -m mypy app/ --ignore-missing-imports
	@echo "✅ Linting complete"

format:
	@echo "✨ Formatting code..."
	cd backend && python -m black app/
	cd backend && python -m isort app/
	@echo "✅ Formatting complete"

# =============================================================================
# Docker
# =============================================================================

docker-build:
	@echo "🐳 Building Docker images..."
	docker-compose build --no-cache
	@echo "✅ Docker images built"

docker-up:
	@echo "🚀 Starting Docker Compose..."
	docker-compose up -d
	@echo "✅ Services started"
	@echo "   Backend:  http://localhost:8000"
	@echo "   Frontend: http://localhost:8501"

docker-down:
	@echo "🛑 Stopping Docker Compose..."
	docker-compose down
	@echo "✅ Services stopped"

docker-logs:
	docker-compose logs -f

docker-clean:
	@echo "🧹 Cleaning Docker resources..."
	docker-compose down -v --rmi all
	docker system prune -f
	@echo "✅ Cleaned"

# =============================================================================
# Kubernetes
# =============================================================================

k8s-deploy:
	@echo "☸️  Deploying to Kubernetes..."
	cd devops/k8s && kubectl apply -k .
	@echo "✅ Deployment complete"

k8s-status:
	@echo "📊 Kubernetes Status:"
	kubectl get pods -n medical-coding
	@echo ""
	kubectl get services -n medical-coding
	@echo ""
	kubectl get ingress -n medical-coding

k8s-logs:
	kubectl logs -f -l app=backend -n medical-coding

k8s-delete:
	@echo "🗑️  Deleting Kubernetes deployment..."
	kubectl delete namespace medical-coding
	@echo "✅ Deployment deleted"

# =============================================================================
# Utilities
# =============================================================================

clean:
	@echo "🧹 Cleaning build artifacts..."
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type f -name ".coverage" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	@echo "✅ Cleaned"

docs:
	@echo "📚 Generating documentation..."
	cd backend && python -m pdoc --html app -o ../docs/api --force
	@echo "✅ Documentation generated"

# Model training (requires Google Colab)
train-info:
	@echo "🧠 Model Training Instructions"
	@echo ""
	@echo "1. Open notebooks/train_icd10_classifier.ipynb in Google Colab"
	@echo "2. Enable GPU runtime (Runtime -> Change runtime type -> GPU)"
	@echo "3. Run all cells to train the model"
	@echo "4. Download the trained model files"
	@echo "5. Place model files in models/ directory"
	@echo ""
	@echo "Required model files:"
	@echo "  - models/icd10_model.pt"
	@echo "  - models/config.json"
	@echo "  - models/label_encoder.pkl"
