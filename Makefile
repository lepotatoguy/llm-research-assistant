.PHONY: setup ingest run ui eval test

setup:
	conda env create -f environment.yml
	@echo "Next: conda activate hybrid-rag"
	@echo "Then: cp .env.example .env  (fill in your keys)"

ingest:
	python app/ingest.py

run:
	uvicorn app.main:app --reload --port 8000

ui:
	streamlit run ui/app.py

eval:
	python eval/evaluate.py

test:
	python -m pytest tests/ -v
