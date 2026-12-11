# Third-party notices

## HT-Demucs ONNX model

- Model: `StemSplitio/htdemucs-onnx`
- File used: `htdemucs_fp16weights.onnx`
- Model card: https://huggingface.co/StemSplitio/htdemucs-onnx
- Model license: MIT (as declared by the model publisher).
- Original model: HT-Demucs by Meta / Facebook Research. See https://github.com/facebookresearch/demucs

## ONNX Runtime Web

- Package: `onnxruntime-web`
- CDN: https://www.jsdelivr.com/package/npm/onnxruntime-web
- License: MIT. See https://github.com/microsoft/onnxruntime

## Implementation reference

- Browser chunking and overlap-add approach adapted from the MIT-licensed `StemSplit/demucs-onnx` project:
  https://github.com/StemSplit/demucs-onnx
- This project does not use the StemSplit hosted API. Audio separation runs in the visitor's browser.

Retain these notices when redistributing the application.
