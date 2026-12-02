"""Shared MASD/DCI entry point for the historical VicEdit pipeline variants."""

from ..utils import PipelineUnit


class VicEditMLLMEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("prompt", "src_video", "ref_image", "icl_example", "icl_modality", "is_video_icl"),
            onload_model_names=("mllm",),
        )

    def process(
        self, pipe, prompt, src_video, ref_image=None, icl_example=None,
        icl_modality=None, is_video_icl=False,
    ):
        if src_video is None or pipe.mllm is None:
            return {}
        if not src_video:
            raise ValueError("The source video must contain at least one frame.")
        pipe.load_models_to_device(self.onload_model_names)
        source = {"src_image": src_video} if len(src_video) == 1 else {"src_video": src_video}
        context = pipe.mllm(
            prompt, **source, ref_image=ref_image, icl_example=icl_example,
            icl_modality=icl_modality, is_video_icl=is_video_icl,
        )
        return {"context": context}
