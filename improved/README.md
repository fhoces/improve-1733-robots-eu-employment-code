# Robots and employment in EU regions (Chiacchio, Petropoulos and Pichler, 2018): code written from the paper

The report is [../IMPROVEMENT-REPORT.md](../IMPROVEMENT-REPORT.md).

The authors published no code and no data. This folder holds code written from the paper for Table 2: the change in exposure to robots of
each NUTS2 region (equation 5), the instrument from the robots of the United Kingdom and Denmark, the employment rate of 18 demographic cells
per region in 1995 and 2007 with the German adjustment of footnote 16, the controls, and the estimates by OLS and two-stage least squares
with wild cluster bootstrap inference. It has been run only on made-up files.

## What each file does

- `code/build.py`: reads the inputs and builds the cell file and the regional variables.
- `code/estimate.py`: OLS and two-stage least squares with errors clustered by country, the wild cluster bootstrap with Webb weights, and the
  wild restricted efficient bootstrap intervals of Davidson and MacKinnon (2010).
- `code/run_all.py`: one command for columns 1 to 8 of Table 2. Writes `results.tsv`, `cells.csv`, `regions.csv`, `counts.json` and `choices.tsv`.
- `code/settings.json`: every choice the paper leaves open, each with its place in the paper. `code/crosswalks/`: three industry maps of ours.
- `test/make_madeup.py`, `test/run_tests.py`, `test/settings-exact.json`: made-up files in the layout of the real ones, and the checks.

## For a holder of the data

Put the files named in `inputs/SOURCES.tsv` in one folder, in the layouts of the made-up files, and run

    python3 code/run_all.py <folder> [<output folder>] [<settings.json>]

The run stops and names any missing file. Before trusting the result, check on the real files the two readings marked "check on access" in
`out/choices.tsv` (the LFS region codes for Germany and the unit of the LFS weight COEFF), and the age codes. The run also stops when the LFS
weight unit puts regional employment on a scale far from the structural business statistics.
