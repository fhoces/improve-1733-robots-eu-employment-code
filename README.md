# Improvement of "The impact of industrial robots on EU employment and wages: A local labour market approach" (Chiacchio, Petropoulos and Pichler)

Bruegel Working Paper 02/2018, 18 April 2018.

**What was improved, and how it was checked: see the report, [IMPROVEMENT-REPORT.md](IMPROVEMENT-REPORT.md).**

This repository holds one improvement made by the census of quantitative analyses of AI and the economy: Python code, written from the paper
by the census project, for every step behind Table 2 (the effect of exposure to robots on employment rates in EU regions, with the two-stage
least squares of columns 7 and 8). **It holds code and no result of the paper.** The robot counts are sold and the survey microdata are given on
application, so the code has been run only on made-up files. **It has never run on the authors' data.** Everything is in `improved/`. It holds
none of the authors' materials and no data.

## Where to get the original materials

- **The paper**: https://www.bruegel.org/working-paper/impact-industrial-robots-eu-employment-and-wages-local-labour-market-approach. The authors
  published no code and no data. Section 2 of the report lists the places searched.
- **IFR World Robotics** (operational stock of robots by country and industry): sold by the International Federation of Robotics, https://ifr.org/worldrobotics.
- **EU Labour Force Survey microdata, 1995 and 2007**, and **ECHP microdata, 1995**: Eurostat, on application by a recognised research entity,
  https://ec.europa.eu/eurostat/web/microdata.
- **Public inputs**: Eurostat regional structural business statistics (sbs_r_nuts03), regional employment rates and population (lfst_r_lfe2emprt,
  lfst_r_lfsd2pop), the NUTS classification and its changes; EU KLEMS (employment and ICT capital); UN Comtrade imports; the OECD employment
  protection indicators; the occupation indices printed by Goos, Manning and Salomons (2014, page 2512). Addresses in `improved/inputs/SOURCES.tsv`.

## Running

Python 3 with numpy and pandas (statsmodels for the tests). From `improved/`:

    python3 test/make_madeup.py inputs/madeup test/truth   # made-up files
    python3 code/run_all.py inputs/madeup                    # Table 2 on the made-up files, about a minute
    python3 test/run_tests.py out/checks.txt                 # all checks and nine planted errors, a few minutes

The command for a holder of the data is in `improved/README.md`.
