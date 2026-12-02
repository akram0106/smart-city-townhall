# Smart City Town Hall

Simulate structured policy discussion with LLM personas and visualize changes in synthetic ratings. Python, OpenAI-compatible API client, JSON, pandas and plotting tools. The reviewed runner contains structured response validation and checkpoint handling. Separate visualization and run metadata support analysis.

## Academic context and attribution

Akram’s individual implementation. Submitted coursework paperwork listed teammates, who did not contribute to the implementation, according to Akram. Results are synthetic model responses. Live mode needs an API account. Teammate consent has been confirmed by Akram. Course publication permission remains to be checked.

## Run

From this directory, install dependencies with `python -m pip install -r requirements.txt` in a virtual environment.

Entry point: `python src/town_hall.py --help`.

## Course evidence and limitations

Saved tables cover five topics, two rounds and five synthetic personas. In one saved run, mean support on residential entry moved from 2.80 to 6.60. The summaries represent simulated ratings. Avoid inferences about actual citizens, causal policy effects or generalization.

## Local preparation

Python sources parsed; application execution pending. Course measurements have not been reproduced here.

Selected files: `src/town_hall.py`, `src/visualize.py`, `src/config.json`.

Use `python src/visualize.py --csv PATH --output demo-output` with your own authorized CSV.

Local smoke check: Passed.

## Data availability

Demo data and generated outputs are excluded. To visualize an existing run, supply a CSV locally.
