"""Ghost Lens: sampling-bias correction for the PS2 bonus mission "The Ghost Population".

Pipeline (python -m echoes.ghost.run):
    clean -> features -> detection -> occupancy (16 stories) -> evaluate + twins -> autopsy + calls -> planner -> report

Every module imports paths, column names and constants from contracts.py. Core processing needs only pandas,
numpy, scipy and scikit-learn and never touches the network. Nothing here imports the heavy ECHOES models.
"""
