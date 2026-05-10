# Dating Market Agent Model

The model source of truth is `dating_model.py`.

Use the notebook as the control panel for changing inputs, running experiments, and
looking at output:

```text
Dating_Model_Experiment.ipynb
```

If needed, install the notebook dependencies:

```powershell
python -m pip install -r requirements.txt
```

You can also run the default experiment from the terminal:

```powershell
python .\run_experiment.py
```

Both the notebook and terminal runner call the same functions from `dating_model.py`.
Raw run-level results are written to:

```text
outputs/reveal_cost_experiment.csv
```
