# PAUQ Error Analysis

This deterministic analysis categorizes failed BM25+E5 RAG predictions on the PAUQ public dev split. It reads cached predictions only and does not call the model API.

Total examples: 1076. Executable examples: 1066. Failed final executions: 528. Final EX over executable examples: 0.505.

| Error category | Count | Share of failures | Share of all examples |
| --- | ---: | ---: | ---: |
| wrong_table_or_column | 423 | 0.801 | 0.397 |
| executable_semantic_mismatch | 71 | 0.134 | 0.067 |
| aggregation_group_order_error | 23 | 0.044 | 0.022 |
| value_or_language_mismatch | 10 | 0.019 | 0.009 |
| invalid_sql | 1 | 0.002 | 0.001 |

## Representative examples

| Category | ID | DB | Gold SQL | Final SQL |
| --- | --- | --- | --- | --- |
| wrong_table_or_column | pauq-dev-0004 | concert_singer | `SELECT avg(age) , min(age) , max(age) FROM singer WHERE country = 'France';` | `SELECT AVG(Age) AS average_age, MIN(Age) AS minimum_age, MAX(Age) AS maximum_age FROM singer WHERE Country = 'Russia';` |
| aggregation_group_order_error | pauq-dev-0018 | concert_singer | `SELECT name , capacity FROM stadium ORDER BY average DESC LIMIT 1;` | `SELECT Name, Capacity FROM stadium WHERE Average = (SELECT MAX(Average) FROM stadium);` |
| executable_semantic_mismatch | pauq-dev-0030 | concert_singer | `SELECT country FROM singer WHERE age > 40 INTERSECT SELECT country FROM singer WHERE age < 30;` | `SELECT DISTINCT Country FROM singer WHERE Age > 40 OR Age < 30;` |
| value_or_language_mismatch | pauq-dev-0182 | flight_2 | `SELECT Abbreviation FROM AIRLINES WHERE Airline = "JetBlue Airways";` | `SELECT Abbreviation FROM airlines WHERE Airline = 'Jetblue Airways';` |
| invalid_sql | pauq-dev-0464 | wta_1 | `SELECT winner_name , winner_rank_points FROM matches GROUP BY winner_name ORDER BY count(*) DESC LIMIT 1;` | `SELECT p.first_name || ' ' || p.last_name AS winner_name, r.ranking_points FROM ( SELECT winner_id, COUNT(*) AS win_c...` |

The categories are deterministic heuristics, not manual labels. Questions are omitted from the compact Markdown report because the source PAUQ CSV cached in this workspace contains mojibake for several Cyrillic fields; full raw fields remain in the per-example CSV artifact.
