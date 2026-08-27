import pytest
from pathlib import Path

from PIL import Image

from backend.blp.engine import BLPEngine
from backend.report_generation.builder import ReportBuilder
from shared.schemas import AnalysisStatus, AcneSeverity, MultiLabelPrediction

CHECKPOINT_DIR = Path("model_service/checkpoints")
DATA_DIR = Path("data")

requires_core_models = pytest.mark.skipif(
    not all((
        (CHECKPOINT_DIR / "acne_model_best.pth").exists(),
        (CHECKPOINT_DIR / "skin_type_model_best.pth").exists(),
    )),
    reason="Core model checkpoints (acne, skin_type) not available",
)
requires_skin_conditions = pytest.mark.skipif(
    not (CHECKPOINT_DIR / "skin_conditions_model_best.pth").exists(),
    reason="skin_conditions checkpoint not trained yet",
)


def _run_full_pipeline(image_path: Path) -> dict:
    from model_service.inference.orchestrator import InferenceOrchestrator

    orchestrator = InferenceOrchestrator()
    engine = BLPEngine()

    img = Image.open(image_path).convert("RGB")
    tensor = orchestrator.transform(img)

    predictions = orchestrator.predict_all(tensor)

    blp_result = engine.process(predictions)

    report = ReportBuilder.build_success_report(predictions, blp_result)

    return {
        "predictions": predictions,
        "blp_result": blp_result,
        "report": report,
    }


@requires_core_models
class TestEndToEndPipeline:
    def test_clear_skin_produces_healthy_report(self):
        clear_dir = DATA_DIR / "acne_severity" / "clear"
        if not clear_dir.exists():
            pytest.skip("Clear images not available")

        images = [p for p in clear_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        if not images:
            pytest.skip("No images found")

        result = _run_full_pipeline(images[0])
        report = result["report"]

        assert report.status == AnalysisStatus.SUCCESS
        assert report.id is not None
        assert report.created_at is not None

        assert report.acne_severity != AcneSeverity.SEVERE

    @requires_skin_conditions
    def test_blackheads_image_flagged_by_multi_label_model(self):
        blackheads_dir = DATA_DIR / "skin_conditions" / "blackheads"
        if not blackheads_dir.exists():
            pytest.skip("Blackheads training images not available")

        images = [p for p in blackheads_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        if not images:
            pytest.skip("No images found")

        result = _run_full_pipeline(images[0])
        report = result["report"]
        skin_pred = result["predictions"].get("skin_conditions")

        assert report.status == AnalysisStatus.SUCCESS
        assert isinstance(skin_pred, MultiLabelPrediction), (
            "skin_conditions must return a MultiLabelPrediction"
        )
        finding_labels = {f.label.value for f in skin_pred.findings}
        assert "blackheads" in finding_labels, (
            f"Expected blackheads in findings, got {finding_labels}. "
            f"Raw scores: {skin_pred.all_scores}"
        )

    def test_pipeline_handles_different_image_sizes(self):
        from model_service.inference.orchestrator import InferenceOrchestrator

        orchestrator = InferenceOrchestrator()
        engine = BLPEngine()

        for size in [(50, 50), (224, 224), (1000, 750), (100, 400)]:
            img = Image.new("RGB", size, color=(180, 150, 130))
            tensor = orchestrator.transform(img)
            predictions = orchestrator.predict_all(tensor)
            blp_result = engine.process(predictions)
            assert blp_result is not None

    def test_pipeline_handles_grayscale_image(self):
        from model_service.inference.orchestrator import InferenceOrchestrator

        orchestrator = InferenceOrchestrator()
        img = Image.new("L", (300, 300), color=128)
        img_rgb = img.convert("RGB")
        tensor = orchestrator.transform(img_rgb)
        predictions = orchestrator.predict_all(tensor)
        assert isinstance(predictions, dict)

    def test_report_has_all_required_fields(self):
        clear_dir = DATA_DIR / "acne_severity" / "clear"
        if not clear_dir.exists():
            pytest.skip("Test images not available")

        images = [p for p in clear_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        if not images:
            pytest.skip("No images found")

        result = _run_full_pipeline(images[0])
        report = result["report"]

        assert report.id is not None
        assert report.status is not None
        assert report.created_at is not None
        assert report.acne_severity is not None
        assert report.acne_confidence is not None
        assert 0.0 <= report.acne_confidence <= 1.0

    def test_multiple_images_produce_consistent_format(self):
        clear_dir = DATA_DIR / "acne_severity" / "clear"
        if not clear_dir.exists():
            pytest.skip("Test images not available")

        images = [p for p in clear_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}][:3]
        if len(images) < 2:
            pytest.skip("Need at least 2 images")

        for img_path in images:
            result = _run_full_pipeline(img_path)
            report = result["report"]
            assert report.status == AnalysisStatus.SUCCESS
            assert isinstance(report.recommendations, list)


@requires_core_models
class TestPipelineRobustness:
    def test_very_dark_image_doesnt_crash(self):
        from model_service.inference.orchestrator import InferenceOrchestrator

        orchestrator = InferenceOrchestrator()
        engine = BLPEngine()

        img = Image.new("RGB", (300, 300), color=(5, 5, 5))
        tensor = orchestrator.transform(img)
        predictions = orchestrator.predict_all(tensor)
        result = engine.process(predictions)
        assert result is not None

    def test_very_bright_image_doesnt_crash(self):
        from model_service.inference.orchestrator import InferenceOrchestrator

        orchestrator = InferenceOrchestrator()
        engine = BLPEngine()

        img = Image.new("RGB", (300, 300), color=(250, 250, 250))
        tensor = orchestrator.transform(img)
        predictions = orchestrator.predict_all(tensor)
        result = engine.process(predictions)
        assert result is not None

    def test_all_models_loaded_and_functional(self):
        from model_service.inference.orchestrator import InferenceOrchestrator

        orchestrator = InferenceOrchestrator()
        assert "acne" in orchestrator.loaded_models
        assert "skin_type" in orchestrator.loaded_models

        img = Image.new("RGB", (300, 300), color=(180, 150, 130))
        tensor = orchestrator.transform(img)
        predictions = orchestrator.predict_all(tensor)

        assert "acne" in predictions
        assert "skin_type" in predictions

        if (CHECKPOINT_DIR / "skin_conditions_model_best.pth").exists():
            assert "skin_conditions" in predictions
            assert isinstance(predictions["skin_conditions"], MultiLabelPrediction)
