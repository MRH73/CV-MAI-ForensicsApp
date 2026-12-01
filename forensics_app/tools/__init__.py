"""Register forensic tools ordered across the 7 logical application domains."""

from __future__ import annotations

# Canonical 7-domain taxonomy for the Precision Forensic Darkroom sidebar.
# Defined before tool imports so UI modules imported by legacy tools can resolve
# domain mappings without circular-import issues.
TOOL_DOMAINS: tuple[str, ...] = (
    "Inspection & Color",
    "Tone & Contrast",
    "Filtering & Edges",
    "Features & Matching",
    "Faces & Biometrics",
    "Bag of Visual Words",
    "Deep Learning & Vision-Language",
)

# Maps pre-migration per-week category labels onto the 7 canonical domains.
# Any updated category string (from WP5A-D or custom tools) passes through unchanged.
LEGACY_CATEGORY_MAP: dict[str, str] = {
    "Starter tools": "Inspection & Color",
    "Color channels": "Inspection & Color",
    "Image processing": "Inspection & Color",
    "Visualization": "Inspection & Color",
    "Contrast": "Tone & Contrast",
    "Filters": "Filtering & Edges",
    "Sharpening": "Filtering & Edges",
    "Convolution": "Filtering & Edges",
    "Edges": "Filtering & Edges",
    "HOG": "Features & Matching",
    "Template matching": "Features & Matching",
    "Detection": "Features & Matching",
    "Faces": "Faces & Biometrics",
    "Bag of visual words": "Bag of Visual Words",
    "Deep learning": "Deep Learning & Vision-Language",
    "Vision-language": "Deep Learning & Vision-Language",
}


def resolve_tool_domain(category: str) -> str:
    """Resolve a legacy tool category label to its canonical domain name."""
    return LEGACY_CATEGORY_MAP.get(category, category)


from .blood_cell_detection import BloodCellDetectionTool
from .bovw_classification import BoVWClassificationTool
from .canny.canny_edge_detection import CannyEdgeDetectionTool
from .canny.canny_edge_visualization import CannyEdgeVisualizationTool
from .channel_split import ChannelSplitTool
from .channel_swap import ChannelSwapTool
from .clip_zero_shot import CLIPZeroShotTool
from .codebook_construction import CodebookConstructionTool
from .contrast.clahe import CLAHETool
from .contrast.contrast_stretching import ContrastStretchingTool
from .contrast.histogram_equalization import HistogramEqualizationTool
from .contrast.histogram_matching import HistogramMatchingTool
from .convolution import ConvolutionTool
from .corner_detection import CornerDetectionTool
from .descriptor_extraction import DescriptorExtractionTool
from .eigenfaces import EigenfacesTool
from .face_detection import FaceDetectionTool
from .face_recognition import FaceRecognitionTool
from .feature_projection import FeatureProjectionTool
from .filters.gaussian_blur import GaussianBlurTool
from .filters.median_filter import MedianFilterTool
from .filters.sobel_filter import SobelFilterTool
from .folder_matching import FolderMatchingTool
from .food_segmentation import FoodSegmentationTool
from .grayscale import GrayscaleTool
from .histogram_visualization import HistogramTool
from .hog.hog_detection import HOGDetectionTool
from .hog.hog_extraction_visualization import HOGExtractionVisualizationTool
from .image_info import ImageInfoTool
from .image_sharpening import ImageSharpeningTool
from .masking import MaskingTool
from .matching import FeatureMatchingTool
from .model_classification import ModelClassificationTool
from .norm_cross_corr import NormCrossCorrelationTool
from .registry import ToolRegistry
from .template_matching import TemplateMatchingTool
from .ultralytics_detection import UltralyticsDetectionTool
from .word_histogram import WordHistogramTool


def build_tool_registry() -> ToolRegistry:
    """Build the ordered registry of all 37 tools grouped across the 7 domains."""
    return ToolRegistry(
        [
            # 1. Inspection & Color
            ImageInfoTool(),
            GrayscaleTool(),
            ChannelSplitTool(),
            ChannelSwapTool(),
            MaskingTool(),
            HistogramTool(),
            # 2. Tone & Contrast
            ContrastStretchingTool(),
            HistogramEqualizationTool(),
            CLAHETool(),
            HistogramMatchingTool(),
            # 3. Filtering & Edges
            GaussianBlurTool(),
            MedianFilterTool(),
            SobelFilterTool(),
            ImageSharpeningTool(),
            ConvolutionTool(),
            CannyEdgeDetectionTool(),
            CannyEdgeVisualizationTool(),
            # 4. Features & Matching
            HOGExtractionVisualizationTool(),
            HOGDetectionTool(),
            NormCrossCorrelationTool(),
            TemplateMatchingTool(),
            CornerDetectionTool(),
            DescriptorExtractionTool(),
            FeatureMatchingTool(),
            FolderMatchingTool(),
            # 5. Faces & Biometrics
            FaceDetectionTool(),
            EigenfacesTool(),
            FaceRecognitionTool(),
            # 6. Bag of Visual Words
            CodebookConstructionTool(),
            WordHistogramTool(),
            BoVWClassificationTool(),
            # 7. Deep Learning & Vision-Language
            ModelClassificationTool(),
            UltralyticsDetectionTool(),
            BloodCellDetectionTool(),
            FoodSegmentationTool(),
            FeatureProjectionTool(),
            CLIPZeroShotTool(),
        ]
    )


__all__ = [
    "LEGACY_CATEGORY_MAP",
    "TOOL_DOMAINS",
    "ToolRegistry",
    "build_tool_registry",
    "resolve_tool_domain",
]
