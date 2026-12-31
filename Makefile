.PHONY: all data generate detectors watermark evaluate figures

all: data generate detectors watermark evaluate figures

data:
	python src/build_dataset.py

generate:
	python src/generate_qwen_groups.py

detectors:
	python src/build_detector_dataset.py
	python src/run_detectors.py

watermark:
	python src/watermark_generate.py
	python src/rewrite_watermarked.py
	python src/watermark_evaluate.py

evaluate:
	python src/evaluate.py
	python src/extension.py

figures:
	python src/analyze.py
