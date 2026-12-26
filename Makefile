PY ?= .venv/bin/python

.PHONY: setup sample data model app all

setup:            ## create the virtual environment
	python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

sample:           ## regenerate the synthetic sample data
	$(PY) scripts/make_sample_data.py

data:             ## load data/raw (or data/sample) into data/spotify.db
	$(PY) -m pipeline.ingest

model:            ## fit the model and write artifacts/
	$(PY) -m pipeline.model

app:              ## launch the Streamlit app
	$(PY) -m streamlit run app/streamlit_app.py

all: data model
