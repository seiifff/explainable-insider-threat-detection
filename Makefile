.PHONY: help install synthetic phase1 verify phase2 phase2-time phase3 dashboard clean check

help:
	@echo "make install     - install dependencies"
	@echo "make synthetic   - generate small CERT-shaped test data into data/raw"
	@echo "make phase1      - legacy phase script (needs compatibility repair)"
	@echo "make verify      - rebuild and assert the output is byte-identical"
	@echo "make phase2      - legacy phase script (needs compatibility repair)"
	@echo "make phase3      - legacy phase script (needs compatibility repair)"
	@echo "make dashboard   - launch the Streamlit analyst dashboard"
	@echo "make check       - print a summary of the built feature table"
	@echo "make clean       - remove interim and processed artefacts"

install:
	pip install -r requirements.txt

synthetic:
	python -m src.make_synthetic

phase1:
	python run_phase1.py

verify:
	python run_phase1.py --verify

phase2:
	python run_phase2.py

phase2-time:
	python run_phase2.py --split time

phase3:
	python run_phase3.py

dashboard:
	streamlit run dashboard.py

check:
	python -m src.check_data

clean:
	rm -rf data/interim/* data/processed/* logs/*.log models/*.joblib outputs/*
	find . -name '__pycache__' -type d -exec rm -rf {} +

