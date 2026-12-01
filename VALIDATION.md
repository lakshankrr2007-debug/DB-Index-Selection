# Validation record

Completed in this session:

- Parsed both main Python modules successfully.
- Ran the synthetic integration suite: 2 tests passed in approximately 20 seconds.
- The suite ran 10 paired seeds (20 runs), repeated seed 1 for both methods,
  and exhausted a 5-bit space with both methods.
- Checked identical paired warmups, exact unique-configuration budgets, monotone
  measured-incumbent histories, selection of measured winners, deterministic
  chromosome sequences, CSV/JSON/chart generation, and termination at exhaustion.
- Prepared every uploaded Q1–Q22 template, including a single-statement CTE for Q15.
- Parsed all 22 prepared statements using pglast's PostgreSQL grammar; each was
  one SELECT/CTE statement. This checks syntax, not schema/type compatibility.
- Loaded the uploaded screening CSV and verified that 16 distinct candidates
  are selected in descending reward order.

Not performed here:

- Connection to the user's PostgreSQL TPC-H database.
- Index creation, query planning, or query execution on that database.
- The actual 20-run TPC-H performance experiment.

No synthetic performance numbers are supplied as TPC-H results. Run the README's
PostgreSQL dry-run, then the 10-seed command on the database host/client setup.
Runtime, optimizer costs, fit quality, and relative winners remain unmeasured
until that experiment completes.
