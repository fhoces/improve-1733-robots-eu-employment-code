# Improvement report: robots and employment in EU regions

| | |
|---|---|
| Study | The impact of industrial robots on EU employment and wages: A local labour market approach |
| Authors | Francesco Chiacchio, Georgios Petropoulos and David Pichler, 2018 |
| Version used | Bruegel Working Paper 02/2018, 18 April 2018, https://www.bruegel.org/working-paper/impact-industrial-robots-eu-employment-and-wages-local-labour-market-approach |
| Census score before | 2 of 6: method described in detail; no code or data published |
| Census score after | 3 of 6: code written from the paper, from the named inputs to Table 2, tested on made-up files; mark "our code, never run on the authors' data" |
| Date | 28 December 2026 |
| Done by | Claude Opus 5.5, under the census project's improvement protocol |
| Cost | 10.22 dollars at API list prices: 4.80 for the searches, the code and its checks and 5.42 for the second check and this repository |

## 1. Summary
The authors published no code and no data, and two key inputs cannot be had for free: the robot counts of the International Federation of Robotics (sold) and the EU Labour Force Survey microdata (given on application). This repository adds code, written from the paper, that goes from the inputs the paper names to the estimates of Table 2 (columns 1 to 8, with the two-stage least squares columns 7 and 8 that carry the headline of 0.16 to 0.20 percentage points). The code has been run only on made-up files of the same layout, where every step matches a separate computation. It has never been run on the authors' data, so the paper's numbers are not reproduced here.

## 2. What the authors published
The paper only. Places searched for code or data:
- 11 December 2026 (census intake): the Bruegel page of the paper (no supplementary files), the three authors' Bruegel profile pages (no links to code or data), GitHub search by title (0 results), Zenodo (one thesis by other people), Harvard Dataverse (0 results), a web search for the title with "replication code data" (no package). The OSF search returned an error.
- 28 December 2026: GitHub repository search by title words and by the authors' names (0 results each), DataCite by title (0 candidates), a web search for a journal version or replication files (none: the paper exists only as the Bruegel working paper, also listed in RePEc and EconBiz). The OSF search interface and the Harvard Dataverse search refused automated requests; both are left for a browser.

## 3. What was improved
- `code/build.py` builds the file of region-by-demographic-cell observations: the exposure to robots of each NUTS2 region (equation 5, with unclassified robots allocated in proportion), the UK and Denmark instrument (the same formula with the robot densities of those two countries, times 3.6, page 11), the employment rate of 18 cells per region in 1995 and 2007 (sex, ages 15-24, 25-54 and 55+, education L, M and H), the German adjustment of footnote 16, and the controls of Table 2 (North dummy, population, working-age share, education share, manufacturing share, routine and offshoring indices, exposure to Chinese and US imports, exposure to ICT capital, equation 6). EPL comes from the OECD indicator, at its 1990 level (column 7) and its change 1985-2007 (column 8).
- `code/estimate.py` estimates equation 3 by OLS and by two-stage least squares with errors clustered by country. It adds the wild cluster bootstrap with Webb six-point weights (page 10) and the wild restricted efficient bootstrap of Davidson and MacKinnon (2010) for the 90 percent intervals of columns 7 and 8.
- `code/settings.json` holds every choice the paper leaves open, each as a named switch with its place in the paper. `code/crosswalks/` holds three industry maps of ours.
- `test/make_madeup.py` writes made-up input files in the layout of the real ones, and the generator's own values of each step. `test/run_tests.py` runs all the checks below.

## 4. How it was checked
All checks were run on made-up files only (`out/checks.txt`, 54 checks; the second check added four).
- Each step against the generator's own arithmetic: the 12 regional variables and the 1,393 cell changes in the employment rate agree to better than one part in a billion. This check found one error of ours on the first run: industry codes of EU KLEMS that cover two robot industries were counted twice. It was fixed before any other result was read.
- Two-stage least squares against two explicit least-squares stages: equal to 10 digits. OLS and its clustered standard error against the statsmodels package: equal.
- An exact variant of the made-up files (no noise, no endogenous term, Germany at NUTS2): columns 6, 7 and 8 return the generator's true coefficient, -0.0018, to within 0.000001.
- Changing the UK and Denmark factor from 3.6 to 1 or to the value fitted by footnote 10 leaves the two-stage coefficients unchanged, as it must.
- Six planted errors, each in a copy of the code, are all caught: 2007 instead of 1995 employment shares, survey weights left out, cells joined to regions on the wrong code, the occupation index summed instead of averaged, unclassified robots dropped, unemployed people counted as employed.
- A check that fell short, kept as frozen before the run: on the noisy made-up files the two-stage estimates (-0.00089 and -0.00122) are not within 0.0004 of the true -0.0018. Their 90 percent intervals contain it. The cause is a property of the method of footnote 16, not an error of the code. For Germany the paper has cell rates only for the whole country in 1995 and for NUTS1 regions in 2007, and scales them by each region's total employment rate. The differences between regions within a cell are lost. On made-up files where these differences are large, the German cells (702 of 1,200) carry much error in the change of the employment rate. Over 12 further sets of made-up files, column 7 averaged -0.0017, close to the true -0.0018, but its spread from one set to the next (standard deviation 0.0052) was more than ten times the tolerance of the test. Without Germany the spread was 0.0008. How large this loss is on the real data cannot be known without the German microdata.
- A second run from a clean copy in a new folder gave identical files.
- A second check, by an agent of the census project that had not built the code: its own code, written from the paper, gave the same 1,393 cell changes (including the German step) and the same controls. With the builder's regional exposures it gave the same column 7 (-0.000886). Its own exposures differ by its own open choices (correlation 0.995), and with them column 7 is +0.0003: on these made-up files the estimate moves with small choices, as the spread above implies.
- Three more planted errors, added by the second check, are caught: every region given the first country's industry densities, the 1995 instead of the 1990 industry employment in equation 5, and the survey weight read in persons instead of thousands.

## 5. What it does not do
- It does not reproduce any number of the paper. It has never been run on the authors' data or on the real inputs.
- It does not compute the Hansen J, Anderson-Rubin and weak-instrument statistics mentioned on page 11, nor the wage results (Table 4) or the subgroup figures.
- The bootstrap intervals are computed by our own code, not by the authors' software, which the paper does not name.
- The made-up files follow the layouts as far as we know them. The LFS region and weight codes are our reading of the user guide and must be checked on access. The Eurostat specification of the survey's variables gives REGION as a two-character NUTS 2 code beside the country code. It does not show the codes used where only the country or NUTS1 is given, nor the unit of the weight.
- The unit of the survey weight matters. Regional employment shares divide SBS persons by employed persons from the survey, while German regions take persons from Eurostat. Read in persons instead of thousands, the weight turns column 7 on the made-up files from -0.00089 to +0.000001. The run now stops when the two sources are far apart. The switch region_total_employment set to sbs removes the dependence.

## 6. Choices the paper does not state
All are in `out/choices.tsv` (53 lines). The ones most likely to matter:
- Which cells enter: a cell enters when it has at least one respondent in both years (the paper goes from 2,088 possible cells to 1,382 without saying why). Missing controls: listwise deletion.
- No regression weights and no cell fixed effects (none are named). LFS rates use the survey weights.
- Robot counts: operational stock. The 1990 industry employment of equation 5: EU KLEMS. Regional employment shares: regional SBS over all employed persons in the LFS.
- Imports: imports from China (or the US) over all imports of the country in the industry, change 1995-2007.
- Germany: footnote 16 applied with the total employment rate of each region. German controls of 1995 use country-level shares.
- Industry maps: three crosswalks of ours. The made-up files are written with the same maps, so the tests cannot find an error in them; they must be read.
- The unit of the survey weight: thousands of persons (see section 5).

## 7. How to get the data
- IFR World Robotics (robot stock by country and industry): sold by the International Federation of Robotics. Not obtained.
- EU Labour Force Survey microdata, 1995 and 2007, and ECHP microdata, 1995: Eurostat, on application by a recognised research entity. Not obtained.
- Public, not fetched here: Eurostat regional SBS (sbs_r_nuts03), Eurostat regional employment rates and population (lfst_r_lfe2emprt, lfst_r_lfsd2pop), EU KLEMS, UN Comtrade, OECD employment protection indicators, the NUTS classification, and the occupation indices printed by Goos, Manning and Salomons (2014, page 2512).
- The repository holds no data. `inputs/SOURCES.tsv` lists each input with its address and the file name the code expects.

## 8. How to run it
Python 3.11 with numpy 1.26 and pandas 2.2; the tests also use statsmodels 0.14. From the folder `improved/`:
- Made-up files: `python3 test/make_madeup.py inputs/madeup test/truth`
- The estimates: `python3 code/run_all.py inputs/madeup` (about one minute; writes `out/`)
- All checks: `python3 test/run_tests.py out/checks.txt` (a few minutes; it makes its own made-up files in a temporary folder)
- On real data: put the files named in `inputs/SOURCES.tsv` in one folder and run `python3 code/run_all.py <folder>`. The run stops and names any missing file.

## 9. Files
- `improved/code/`: `build.py` (the cell file and the regional variables), `estimate.py` (OLS, two-stage least squares, bootstraps), `run_all.py` (one command for Table 2), `settings.json` (every open choice), `crosswalks/` (three industry maps of ours).
- `improved/test/`: `make_madeup.py` (made-up files and the generator's own values), `run_tests.py` (all checks, with nine planted errors), `settings-exact.json` (settings of the exact variant).
- `improved/inputs/SOURCES.tsv`: each input, its public address or how to obtain it, and the file name the code expects. No data.
- `improved/out/`: results on made-up files (`results.tsv`, `cells.csv`, `regions.csv`, `counts.json`), `choices.tsv` and `checks.txt`.
- `improved/log/frozen.txt`: the note written before any result.
