PYTHON ?= python3

.PHONY: test demo bench fault-replay correction-replay correction-bench serve

test:
	PYTHONPATH=src $(PYTHON) -m unittest discover -s tests -p "test_*.py" -v

demo:
	PYTHONPATH=src $(PYTHON) -m hvdc_dga_fusion.cli demo

bench:
	PYTHONPATH=src $(PYTHON) -m hvdc_dga_fusion.cli bench --items 2000

fault-replay:
	PYTHONPATH=src $(PYTHON) -m hvdc_dga_fusion.cli fault-replay

correction-replay:
	PYTHONPATH=src $(PYTHON) -m hvdc_dga_fusion.cli correction-replay

correction-bench:
	PYTHONPATH=src $(PYTHON) -m hvdc_dga_fusion.cli correction-bench --items 400

serve:
	PYTHONPATH=src $(PYTHON) -m hvdc_dga_fusion.cli serve --host 0.0.0.0 --port 8000
