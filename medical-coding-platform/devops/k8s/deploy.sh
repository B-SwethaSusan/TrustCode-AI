#!/bin/bash
# Kubernetes Deployment Script
# Usage: ./deploy.sh [namespace] [environment]

set -e

NAMESPACE=${1:-medical-coding}
ENVIRONMENT=${2:-production}

echo "🚀 Deploying Medical Coding Platform to Kubernetes"
echo "   Namespace: $NAMESPACE"
echo "   Environment: $ENVIRONMENT"
echo ""

# Check if kubectl is available
if ! command -v kubectl &> /dev/null; then
    echo "❌ kubectl not found. Please install kubectl first."
    exit 1
fi

# Check cluster connection
echo "📡 Checking cluster connection..."
if ! kubectl cluster-info &> /dev/null; then
    echo "❌ Cannot connect to Kubernetes cluster. Check your kubeconfig."
    exit 1
fi
echo "✅ Connected to cluster"

# Create namespace
echo ""
echo "📁 Creating namespace..."
kubectl apply -f namespace.yaml

# Apply ConfigMap
echo "⚙️  Applying configuration..."
kubectl apply -f configmap.yaml

# Apply PVC
echo "💾 Creating persistent storage..."
kubectl apply -f pvc.yaml

# Deploy backend
echo "🔧 Deploying backend..."
kubectl apply -f backend-deployment.yaml

# Wait for backend to be ready
echo "⏳ Waiting for backend to be ready..."
kubectl rollout status deployment/backend -n $NAMESPACE --timeout=300s

# Deploy frontend
echo "🎨 Deploying frontend..."
kubectl apply -f frontend-deployment.yaml

# Wait for frontend to be ready
echo "⏳ Waiting for frontend to be ready..."
kubectl rollout status deployment/frontend -n $NAMESPACE --timeout=180s

# Apply HPA
echo "📈 Applying auto-scaling policies..."
kubectl apply -f hpa.yaml

# Apply Ingress
echo "🌐 Configuring ingress..."
kubectl apply -f ingress.yaml

echo ""
echo "✅ Deployment complete!"
echo ""
echo "📊 Deployment status:"
kubectl get pods -n $NAMESPACE
echo ""
kubectl get services -n $NAMESPACE
echo ""
kubectl get ingress -n $NAMESPACE

echo ""
echo "📝 Next steps:"
echo "   1. Update ingress host to your domain"
echo "   2. Configure TLS/SSL certificates"
echo "   3. Upload trained models to PVC"
echo "   4. Monitor with: kubectl logs -f -l app=backend -n $NAMESPACE"
