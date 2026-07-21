.PHONY: help install test ask app train

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

install:   ## Install dependencies
	pip install -r requirements.txt

test:      ## Run the test suite (no API key needed)
	python -m pytest tests/ -q

app:       ## Launch the Streamlit Copilot UI
	streamlit run app/copilot_app.py

ask:       ## Ask one question, e.g. make ask Q="skip rate by source"
	python scripts/ask.py "$(Q)"

train:     ## Train + evaluate the skip-prediction model
	python models/train_skip_model.py
