from rest_framework.decorators import api_view, permission_classes
from rest_framework.permissions import AllowAny
from rest_framework.response import Response

from ml.model_loader import get_predictor


@api_view(["GET"])
@permission_classes([AllowAny])
def health(request):
    predictor = get_predictor()
    if not predictor.is_trained:
        predictor.load_artifacts()
    ready = bool(predictor.is_trained)
    return Response(
        {
            "status": "ok" if ready else "degraded",
            "service": "diabetes-risk-prediction",
            "model_ready": ready,
        },
        status=200 if ready else 503,
    )
