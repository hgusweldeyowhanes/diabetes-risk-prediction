from rest_framework import serializers

from ml.clinical_screen import ogtt_lab_flags

from .models import MLModel, Prediction

DATASET_NOTE = (
    "The lab model was trained on the Pima Indian Diabetes dataset: adult women, "
    "2-hour OGTT glucose in mg/dL, and diastolic blood pressure. It is a screening "
    "aid, not a diagnosis. Men and other groups should treat the score as approximate."
)


class BiomarkerInputSerializer(serializers.Serializer):
    pregnancies = serializers.IntegerField(min_value=0, max_value=20)
    glucose = serializers.IntegerField(min_value=0, max_value=400)
    blood_pressure = serializers.IntegerField(min_value=0, max_value=202)
    skin_thickness = serializers.IntegerField(min_value=0, max_value=200)
    insulin = serializers.IntegerField(min_value=0, max_value=900)
    bmi = serializers.FloatField(min_value=0.0, max_value=70.0)
    diabetes_pedigree_function = serializers.FloatField(min_value=0.0, max_value=3.0)
    age = serializers.IntegerField(min_value=1, max_value=120)
    sex = serializers.ChoiceField(choices=["F", "M", "U"], required=False, default="U")
    waist_cm = serializers.FloatField(min_value=40, max_value=200, required=False, allow_null=True)
    physically_active = serializers.BooleanField(required=False, default=True)
    family_history = serializers.BooleanField(required=False, default=False)
    patient_id = serializers.IntegerField(required=False, allow_null=True)

    def validate(self, data):
        if (
            data["glucose"] == 0
            and data["blood_pressure"] == 0
            and data["bmi"] == 0
            and data["age"] == 0
        ):
            raise serializers.ValidationError(
                "Glucose, blood pressure, BMI, and age cannot all be zero."
            )
        return data


class PredictionSerializer(serializers.ModelSerializer):
    prediction = serializers.SerializerMethodField()
    lab_flags = serializers.SerializerMethodField()
    dataset_note = serializers.SerializerMethodField()
    patient_name = serializers.SerializerMethodField()

    class Meta:
        model = Prediction
        fields = (
            "id",
            "patient",
            "patient_name",
            "pregnancies",
            "glucose",
            "blood_pressure",
            "skin_thickness",
            "insulin",
            "bmi",
            "diabetes_pedigree_function",
            "age",
            "sex",
            "screening",
            "prediction",
            "prediction_result",
            "probability",
            "risk_level",
            "risk_class",
            "confidence",
            "model_votes",
            "clinical_guidance",
            "local_explanation",
            "counterfactuals",
            "feature_analysis",
            "lab_flags",
            "dataset_note",
            "created_at",
        )
        read_only_fields = fields

    def get_prediction(self, obj):
        return "Diabetic" if obj.prediction_result else "Not Diabetic"

    def get_lab_flags(self, obj):
        return ogtt_lab_flags(
            glucose=obj.glucose,
            blood_pressure=obj.blood_pressure,
            bmi=obj.bmi,
        )

    def get_dataset_note(self, obj):
        return DATASET_NOTE

    def get_patient_name(self, obj):
        patient = obj.patient
        if patient is None:
            return None
        name = f"{patient.first_name or ''} {patient.last_name or ''}".strip()
        return name or patient.external_id or f"#{patient.id}"


class MLModelSerializer(serializers.ModelSerializer):
    class Meta:
        model = MLModel
        fields = (
            "id",
            "name",
            "model_type",
            "version",
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "roc_auc",
            "is_active",
            "trained_on",
            "feature_importance",
        )
