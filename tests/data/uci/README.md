# Excerpts from the UCI Machine Learning Repository

These files test what AGE-ML infers from data that others published. They are for tests only and are
not part of the distributed package.

Each dataset is licensed by its creators under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode). `datasets.yaml` gives the
creators, the DOI and the identifier of each; its page is
`https://archive.ics.uci.edu/dataset/IDENTIFIER`. They were downloaded on 30 December 2026.

Changes: the files were rewritten with commas, lines end with LF, and those without a header got the
column names that the documentation gives, shortened. Only the first 250 rows are kept, except for
`iris`, whose rows are sorted by class. Values, including `?` for missing ones, are as published.
`wine-quality` is the red wines, `bike-sharing` the daily counts, `student-performance` the
mathematics course, `heart-disease` the Cleveland data, `occupancy` the first test file and
`bank-marketing` its small version.
